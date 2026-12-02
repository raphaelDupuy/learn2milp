#include "problems/CombinatorialAuction.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <scip/cons_linear.h>

bool validateCombinatorialAuctionInstance(
    const CombinatorialAuctionInstance& instance,
    std::string& errorMessage
)
{
    const int bids = static_cast<int>(instance.prices.size());

    for (int j = 0; j < bids; ++j)
    {
        if (!std::isfinite(instance.prices[j]) || instance.prices[j] <= 0.0)
        {
            errorMessage = "bid " + std::to_string(j)
                + " has a price that is not a positive number.";
            return false;
        }
    }

    for (std::size_t i = 0; i < instance.items.size(); ++i)
    {
        if (instance.items[i].empty())
        {
            errorMessage = "item " + std::to_string(i) + " has no bid.";
            return false;
        }

        for (const int j : instance.items[i])
        {
            if (j < 0 || j >= bids)
            {
                errorMessage = "item " + std::to_string(i)
                    + " has a bid outside [0, " + std::to_string(bids) + ").";
                return false;
            }
        }
    }

    return true;
}

std::vector<std::vector<int>> canonicalAuctionItems(
    const CombinatorialAuctionInstance& instance
)
{
    std::vector<std::vector<int>> items = instance.items;

    for (auto& item : items)
    {
        std::sort(item.begin(), item.end());
        item.erase(std::unique(item.begin(), item.end()), item.end());
    }

    return items;
}

MISInstance auctionConflictGraph(const CombinatorialAuctionInstance& instance)
{
    const int bids = static_cast<int>(instance.prices.size());
    std::vector<std::pair<int, int>> edges;

    for (const auto& item : canonicalAuctionItems(instance))
    {
        for (std::size_t a = 0; a < item.size(); ++a)
        {
            for (std::size_t b = a + 1; b < item.size(); ++b)
                edges.emplace_back(item[a], item[b]);
        }
    }

    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    return MISInstance{bids, std::move(edges)};
}

SCIP_RETCODE buildCombinatorialAuctionModel(
    SCIP* scip,
    const CombinatorialAuctionInstance& instance,
    std::vector<SCIP_VAR*>& vars
)
{
    std::string error;

    if (!validateCombinatorialAuctionInstance(instance, error))
        return SCIP_INVALIDDATA;

    const std::vector<std::vector<int>> items = canonicalAuctionItems(instance);
    const int bids = static_cast<int>(instance.prices.size());

    SCIP_CALL(SCIPcreateProbBasic(scip, "combinatorial_auction"));
    SCIP_CALL(SCIPsetObjsense(scip, SCIP_OBJSENSE_MAXIMIZE));

    vars.assign(bids, nullptr);

    for (int j = 0; j < bids; ++j)
    {
        const std::string name = "x_" + std::to_string(j);
        SCIP_VAR* var = nullptr;

        SCIP_CALL(SCIPcreateVarBasic(
            scip, &var, name.c_str(), 0.0, 1.0, instance.prices[j],
            SCIP_VARTYPE_BINARY));
        SCIP_CALL(SCIPaddVar(scip, var));

        // The problem keeps the variable; vars only points to it.
        vars[j] = var;
        SCIP_CALL(SCIPreleaseVar(scip, &var));
    }

    for (std::size_t i = 0; i < items.size(); ++i)
    {
        const std::string name = "item_" + std::to_string(i);
        SCIP_CONS* cons = nullptr;

        SCIP_CALL(SCIPcreateConsBasicLinear(
            scip, &cons, name.c_str(), 0, nullptr, nullptr,
            -SCIPinfinity(scip), 1.0));

        for (const int j : items[i])
            SCIP_CALL(SCIPaddCoefLinear(scip, cons, vars[j], 1.0));

        SCIP_CALL(SCIPaddCons(scip, cons));
        SCIP_CALL(SCIPreleaseCons(scip, &cons));
    }

    return SCIP_OKAY;
}
