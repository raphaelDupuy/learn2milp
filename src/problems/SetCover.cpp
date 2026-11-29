#include "problems/SetCover.hpp"

#include <algorithm>
#include <cmath>

#include <scip/cons_linear.h>

bool validateSetCoverInstance(
    const SetCoverInstance& instance,
    std::string& errorMessage
)
{
    const int columns = static_cast<int>(instance.costs.size());

    for (int j = 0; j < columns; ++j)
    {
        if (!std::isfinite(instance.costs[j]) || instance.costs[j] <= 0.0)
        {
            errorMessage = "column " + std::to_string(j)
                + " has a cost that is not a positive number.";
            return false;
        }
    }

    for (std::size_t r = 0; r < instance.rows.size(); ++r)
    {
        if (instance.rows[r].empty())
        {
            errorMessage = "row " + std::to_string(r) + " has no column.";
            return false;
        }

        for (const int j : instance.rows[r])
        {
            if (j < 0 || j >= columns)
            {
                errorMessage = "row " + std::to_string(r)
                    + " has a column outside [0, "
                    + std::to_string(columns) + ").";
                return false;
            }
        }
    }

    return true;
}

std::vector<std::vector<int>> canonicalSetCoverRows(
    const SetCoverInstance& instance
)
{
    std::vector<std::vector<int>> rows = instance.rows;

    for (auto& row : rows)
    {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }

    return rows;
}

SCIP_RETCODE buildSetCoverModel(
    SCIP* scip,
    const SetCoverInstance& instance,
    std::vector<SCIP_VAR*>& vars
)
{
    std::string error;

    if (!validateSetCoverInstance(instance, error))
        return SCIP_INVALIDDATA;

    const std::vector<std::vector<int>> rows = canonicalSetCoverRows(instance);
    const int columns = static_cast<int>(instance.costs.size());

    SCIP_CALL(SCIPcreateProbBasic(scip, "set_cover"));
    SCIP_CALL(SCIPsetObjsense(scip, SCIP_OBJSENSE_MINIMIZE));

    vars.assign(columns, nullptr);

    for (int j = 0; j < columns; ++j)
    {
        const std::string name = "x_" + std::to_string(j);
        SCIP_VAR* var = nullptr;

        SCIP_CALL(SCIPcreateVarBasic(
            scip, &var, name.c_str(), 0.0, 1.0, instance.costs[j],
            SCIP_VARTYPE_BINARY));
        SCIP_CALL(SCIPaddVar(scip, var));

        // The problem keeps the variable; vars only points to it.
        vars[j] = var;
        SCIP_CALL(SCIPreleaseVar(scip, &var));
    }

    for (std::size_t r = 0; r < rows.size(); ++r)
    {
        const std::string name = "cover_" + std::to_string(r);
        SCIP_CONS* cons = nullptr;

        SCIP_CALL(SCIPcreateConsBasicLinear(
            scip, &cons, name.c_str(), 0, nullptr, nullptr, 1.0,
            SCIPinfinity(scip)));

        for (const int j : rows[r])
            SCIP_CALL(SCIPaddCoefLinear(scip, cons, vars[j], 1.0));

        SCIP_CALL(SCIPaddCons(scip, cons));
        SCIP_CALL(SCIPreleaseCons(scip, &cons));
    }

    return SCIP_OKAY;
}
