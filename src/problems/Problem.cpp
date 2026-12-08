#include "problems/Problem.hpp"

#include <algorithm>
#include <utility>

#include "io/MISInstanceIO.hpp"
#include "problems/DominatingSet.hpp"

const char* problemTypeName(ProblemType type)
{
    switch (type)
    {
    case ProblemType::MaximumIndependentSet:
        return "mis";
    case ProblemType::MinimumDominatingSet:
        return "dominating";
    case ProblemType::SetCover:
        return "setcover";
    case ProblemType::CombinatorialAuction:
        return "cauctions";
    }

    return "unknown";
}

bool parseProblemType(const std::string& name, ProblemType& type)
{
    for (const ProblemType candidate :
         {ProblemType::MaximumIndependentSet,
          ProblemType::MinimumDominatingSet,
          ProblemType::SetCover,
          ProblemType::CombinatorialAuction})
    {
        if (name == problemTypeName(candidate))
        {
            type = candidate;
            return true;
        }
    }

    return false;
}

const char* problemInstanceExtension(ProblemType type)
{
    switch (type)
    {
    case ProblemType::SetCover:
        return ".scp";
    case ProblemType::CombinatorialAuction:
        return ".cauc";
    default:
        return ".mis";
    }
}

ProblemInstance ProblemInstance::fromGraph(ProblemType type, MISInstance graph)
{
    ProblemInstance instance;
    instance.type = type;
    instance.graph = std::move(graph);
    return instance;
}

ProblemInstance ProblemInstance::fromSetCover(SetCoverInstance setCover)
{
    ProblemInstance instance;
    instance.type = ProblemType::SetCover;
    instance.graph = MISInstance{static_cast<int>(setCover.costs.size()), {}};
    instance.setCover = std::move(setCover);
    return instance;
}

ProblemInstance ProblemInstance::fromAuction(CombinatorialAuctionInstance auction)
{
    ProblemInstance instance;
    instance.type = ProblemType::CombinatorialAuction;

    std::string error;

    // The conflict graph needs bids in range; an invalid auction keeps an
    // empty graph and fails validation.
    if (validateCombinatorialAuctionInstance(auction, error))
        instance.graph = auctionConflictGraph(auction);

    instance.auction = std::move(auction);
    return instance;
}

bool validateProblemInstance(
    const ProblemInstance& instance,
    std::string& errorMessage
)
{
    if (!validateMISInstance(instance.graph, errorMessage))
        return false;

    if (instance.type == ProblemType::CombinatorialAuction)
    {
        if (!validateCombinatorialAuctionInstance(instance.auction, errorMessage))
            return false;

        const MISInstance conflicts = auctionConflictGraph(instance.auction);

        if (instance.graph.n != conflicts.n
            || instance.graph.edges != conflicts.edges)
        {
            errorMessage = "the graph of a combinatorial auction instance "
                "must be its conflict graph.";
            return false;
        }

        return true;
    }

    if (instance.type != ProblemType::SetCover)
        return true;

    if (!validateSetCoverInstance(instance.setCover, errorMessage))
        return false;

    if (instance.graph.n != static_cast<int>(instance.setCover.costs.size())
        || !instance.graph.edges.empty())
    {
        errorMessage = "the graph of a set cover instance must have one "
            "vertex per column and no edge.";
        return false;
    }

    return true;
}

long long numberOfConstraints(const ProblemInstance& instance)
{
    switch (instance.type)
    {
    case ProblemType::MaximumIndependentSet:
        return static_cast<long long>(instance.graph.edges.size());
    case ProblemType::MinimumDominatingSet:
        return instance.graph.n;
    case ProblemType::SetCover:
        return static_cast<long long>(instance.setCover.rows.size());
    case ProblemType::CombinatorialAuction:
        return static_cast<long long>(instance.auction.items.size());
    }

    return 0;
}

std::vector<std::vector<int>> coveringRows(const ProblemInstance& instance)
{
    switch (instance.type)
    {
    case ProblemType::MaximumIndependentSet:
    case ProblemType::CombinatorialAuction:
        return {};

    case ProblemType::MinimumDominatingSet:
    {
        const MISInstance& graph = instance.graph;
        std::vector<std::vector<int>> rows(graph.n);

        for (int v = 0; v < graph.n; ++v)
            rows[v].push_back(v);

        for (const auto& [u, v] : graph.edges)
        {
            rows[u].push_back(v);
            rows[v].push_back(u);
        }

        for (auto& row : rows)
        {
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
        }

        return rows;
    }

    case ProblemType::SetCover:
        return canonicalSetCoverRows(instance.setCover);
    }

    return {};
}

std::vector<std::vector<int>> packingRows(const ProblemInstance& instance)
{
    if (instance.type == ProblemType::CombinatorialAuction)
        return canonicalAuctionItems(instance.auction);

    return {};
}

std::vector<double> objectiveCoefficients(const ProblemInstance& instance)
{
    if (instance.type == ProblemType::SetCover)
        return instance.setCover.costs;

    if (instance.type == ProblemType::CombinatorialAuction)
        return instance.auction.prices;

    return std::vector<double>(std::max(instance.graph.n, 0), 1.0);
}

SCIP_RETCODE buildProblemModel(
    SCIP* scip,
    const ProblemInstance& instance,
    std::vector<SCIP_VAR*>& vars
)
{
    switch (instance.type)
    {
    case ProblemType::MaximumIndependentSet:
        return buildMISModel(scip, instance.graph, vars);
    case ProblemType::MinimumDominatingSet:
        return buildDominatingSetModel(scip, instance.graph, vars);
    case ProblemType::SetCover:
        if (instance.graph.n != static_cast<int>(instance.setCover.costs.size()))
            return SCIP_INVALIDDATA;
        return buildSetCoverModel(scip, instance.setCover, vars);
    case ProblemType::CombinatorialAuction:
        if (instance.graph.n != static_cast<int>(instance.auction.prices.size()))
            return SCIP_INVALIDDATA;
        SCIP_CALL(buildCombinatorialAuctionModel(scip, instance.auction, vars));

        // Presolve aggregates bids of these instances, about 7 in 100 at
        // 200 items and 1000 bids: two bids then share one LP column, or a
        // bid is multi-aggregated and SCIP no longer maintains its local
        // bounds. Every vertex must have its own column and a known state
        // for the samples and the features, so aggregations are forbidden
        // for every branching rule. On five pilot instances, relpscost
        // takes 0.98 of its time with full presolve (geometric mean).
        SCIP_CALL(SCIPsetBoolParam(scip, "presolving/donotaggr", TRUE));
        SCIP_CALL(SCIPsetBoolParam(scip, "presolving/donotmultaggr", TRUE));

        // With both flags set, the dual presolving of SCIP 10.1.0's set
        // packing handler returns wrong optima (2 of 60 instances of
        // ca200, and seeds 2 and 5 of test_CombinatorialAuction); without
        // it, every known case is solved to its true optimum.
        SCIP_CALL(SCIPsetBoolParam(scip, "constraints/setppc/dualpresolving", FALSE));
        return SCIP_OKAY;
    }

    return SCIP_INVALIDDATA;
}
