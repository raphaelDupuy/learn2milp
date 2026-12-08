#pragma once

#include <string>
#include <vector>

#include <scip/scip.h>

#include "problems/CombinatorialAuction.hpp"
#include "problems/MIS.hpp"
#include "problems/SetCover.hpp"

/*
 * The problems the chain solves, all with one binary variable x_v per
 * vertex of a graph. The branching rules, the features and the samples
 * only see the graph, its covering or packing rows and these variables,
 * so the same chain serves every problem of this list.
 */
enum class ProblemType
{
    // Maximum independent set: max sum x_v, x_u + x_v <= 1 on every edge.
    MaximumIndependentSet,
    // Minimum dominating set: min sum x_v, and every vertex is in the set
    // or has a neighbour in it: x_v + sum of x_u over N(v) >= 1.
    MinimumDominatingSet,
    // Set cover (problems/SetCover.hpp): one vertex per column, and a
    // graph without edges.
    SetCover,
    // Combinatorial auction (problems/CombinatorialAuction.hpp): one
    // vertex per bid, the conflict graph, and the items as packing rows.
    CombinatorialAuction
};

// Names used on the command line and in result tables: "mis",
// "dominating", "setcover" and "cauctions".
const char* problemTypeName(ProblemType type);

bool parseProblemType(const std::string& name, ProblemType& type);

// Extension of the instance files: ".mis" for the problems posed on a
// graph, ".scp" for the set cover, ".cauc" for the combinatorial auction.
const char* problemInstanceExtension(ProblemType type);

struct ProblemInstance
{
    ProblemType type = ProblemType::MaximumIndependentSet;

    // The variables are its vertices. For the set cover, one vertex per
    // column and no edge; for the combinatorial auction, one vertex per
    // bid and the conflict graph.
    MISInstance graph{0, {}};

    // Set cover only.
    SetCoverInstance setCover;

    // Combinatorial auction only.
    CombinatorialAuctionInstance auction;

    static ProblemInstance fromGraph(ProblemType type, MISInstance graph);
    static ProblemInstance fromSetCover(SetCoverInstance setCover);
    static ProblemInstance fromAuction(CombinatorialAuctionInstance auction);
};

// Checks the graph (validateMISInstance()) and, for the set cover, the
// set cover instance and that the graph has one vertex per column and no
// edge; for the combinatorial auction, the auction and that the graph is
// its conflict graph. On failure, errorMessage describes the first problem found.
bool validateProblemInstance(
    const ProblemInstance& instance,
    std::string& errorMessage
);

// Number of constraints of the model: edges for the MIS, vertices for
// the dominating set, rows for the set cover, items for the auction.
long long numberOfConstraints(const ProblemInstance& instance);

/*
 * Covering rows of the problem, as the covering features see them
 * (learning/MISBranchingFeatures.h): the closed neighbourhoods for the
 * dominating set, the rows for the set cover, each sorted and without
 * duplicates; none for the MIS and the combinatorial auction.
 */
std::vector<std::vector<int>> coveringRows(const ProblemInstance& instance);

/*
 * Packing rows of the problem (sum of x_u over the vertices u of the row
 * <= 1), as the packing features see them: the items of the
 * combinatorial auction, each sorted and without duplicates; none for
 * the other problems.
 */
std::vector<std::vector<int>> packingRows(const ProblemInstance& instance);

// Objective coefficient of every variable, in absolute value: 1, except
// for the set cover whose coefficients are the costs and the
// combinatorial auction whose coefficients are the prices.
std::vector<double> objectiveCoefficients(const ProblemInstance& instance);

/*
 * Creates the problem in scip and stores the vertex variables in vars
 * (owned by the problem, not captured for the caller). Returns
 * SCIP_INVALIDDATA, without creating anything, if the instance is not
 * valid. For the combinatorial auction, it also forbids the aggregation
 * of variables in presolve (presolving/donotaggr and
 * presolving/donotmultaggr), so that every vertex keeps its own LP column
 * and a known state, and turns off the dual presolving of set packing
 * constraints, which gives wrong optima in SCIP 10.1.0 when aggregations
 * are forbidden.
 */
SCIP_RETCODE buildProblemModel(
    SCIP* scip,
    const ProblemInstance& instance,
    std::vector<SCIP_VAR*>& vars
);
