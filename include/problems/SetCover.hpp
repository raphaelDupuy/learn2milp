#pragma once

#include <string>
#include <vector>

#include <scip/scip.h>

/*
 * A set cover instance: choose columns of least total cost so that every
 * row contains a chosen column.
 *
 *     min  sum of c_j x_j
 *     s.t. sum of x_j over the columns j of row r >= 1   for every row r
 *          x_j binary
 */
struct SetCoverInstance
{
    // Cost of each column, positive.
    std::vector<double> costs;

    // Columns of each row, numbered from 0.
    std::vector<std::vector<int>> rows;
};

// Checks that every cost is positive and finite and that every row has
// at least one column, all in [0, number of columns). Duplicate columns
// in a row are allowed (counted once). On failure, errorMessage describes
// the first problem found.
bool validateSetCoverInstance(
    const SetCoverInstance& instance,
    std::string& errorMessage
);

// Rows without duplicate columns, each sorted by increasing column.
std::vector<std::vector<int>> canonicalSetCoverRows(
    const SetCoverInstance& instance
);

/*
 * Creates the problem in scip and stores the column variables x_j in
 * vars (owned by the problem, not captured for the caller). Returns
 * SCIP_INVALIDDATA, without creating anything, if the instance is not
 * valid.
 */
SCIP_RETCODE buildSetCoverModel(
    SCIP* scip,
    const SetCoverInstance& instance,
    std::vector<SCIP_VAR*>& vars
);
