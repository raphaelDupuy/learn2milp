#ifndef LEARN2MILP_MIS_BRANCHING_FEATURES_H
#define LEARN2MILP_MIS_BRANCHING_FEATURES_H

#include "branching/MISStrongBranchingCollector.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Features describing the branching candidates of one node.
 *
 * This is the single implementation of the features: the same function
 * is used offline, to turn collected samples into training data, and
 * online, inside the learned branching rule. A model must only be used
 * with the feature set it was trained on, identified by
 * MIS_BRANCHING_FEATURE_SET_VERSION and by the feature names.
 *
 * Inputs are limited to what a collected sample contains: the graph and
 * its covering rows, the state of every vertex, the depth of the node,
 * its distance to the incumbent, and the LP value and search history of
 * each candidate. Notation for a candidate vertex v with LP value x:
 *
 *   N     neighbours of v in the graph
 *   free  vertices not fixed by the local bounds
 *   frac  vertices with a fractional LP value (the candidates)
 *   x_u   LP value of vertex u (0 or 1 when u is not fractional)
 *
 * Features, in column order:
 *
 *    0 lp_value                         x
 *    1 fractionality                    min(x, 1 - x)
 *    2 degree                           |N|
 *    3 free_degree                      |N & free|
 *    4 fractional_degree                |N & frac|
 *    5 neighbour_lp_sum                 sum of x_u over N
 *    6 neighbour_lp_max                 max of x_u over N (0 if N is empty)
 *    7 tight_edges                      free neighbours u with x_u + x >= 1
 *    8 up_mass_change                   neighbour_lp_sum - (1 - x): LP value
 *                                       lost at first order when x is set
 *                                       to 1 and its neighbours to 0
 *    9 neighbour_fractional_degree_sum  sum of fractional_degree(u) over
 *                                       N & frac
 *   10 fractional_triangles             edges between two vertices of
 *                                       N & frac
 *   11 lp_value_times_neighbour_sum     x * neighbour_lp_sum
 *   12 lp_value_relative                x / largest x among candidates
 *   13 neighbour_lp_sum_relative        neighbour_lp_sum / largest one
 *                                       among candidates (0 if all are 0)
 *   14 fractional_degree_relative       fractional_degree / largest one
 *                                       among candidates (0 if all are 0)
 *   15 node_depth                       depth of the node in the tree
 *   16 candidate_fraction               candidates / vertices
 *   17 fixed_fraction                   fixed vertices / vertices
 *
 *   18 two_hop_lp_sum                   sum of neighbour_lp_sum(u) over N
 *   19 neighbour_lp_min                 min of x_u over N & frac (1 if empty)
 *   20 down_room                        sum over N & free of the room left
 *                                       for u to grow if x were set to 0:
 *                                       max(0, 1 - x_u - largest LP value
 *                                       among the other neighbours of u)
 *   21 blocked_neighbours               vertices u of N & free for which x
 *                                       is larger than the LP value of
 *                                       every other neighbour of u
 *   22 clique_weight                    LP weight (sum of LP values, x
 *                                       included) of a clique grown
 *                                       greedily from v through N & frac
 *                                       by decreasing LP value
 *   23 clique_size                      number of vertices of that clique
 *   24 tight_cliques                    among the cliques grown the same
 *                                       way from each vertex of N & frac,
 *                                       those with an LP weight >= 1
 *   25 clique_weight_mean               mean LP weight of those cliques
 *                                       (x if N & frac is empty)
 *   26 clique_weight_min                smallest LP weight of those cliques
 *   27 lp_value_rank                    share of the candidates with a
 *                                       smaller x
 *   28 neighbour_lp_sum_rank            same for neighbour_lp_sum
 *   29 up_mass_change_rank              same for up_mass_change
 *   30 pseudocost_down                  history of the candidate (see
 *   31 pseudocost_up                    MISCandidateHistory)
 *   32 pseudocost_count_down
 *   33 pseudocost_count_up
 *   34 pseudocost_score                 max(pseudocost_down * x, e) *
 *                                       max(pseudocost_up * (1 - x), e),
 *                                       e = 1e-6: the score of SCIP's
 *                                       pseudo-cost branching
 *   35 pseudocost_score_relative        pseudocost_score / largest one
 *                                       among candidates
 *   36 pseudocost_score_rank            share of the candidates with a
 *                                       smaller pseudocost_score
 *   37 inferences_down                  history of the candidate
 *   38 inferences_up
 *   39 cutoffs_down
 *   40 cutoffs_up
 *   41 conflict_score_relative          conflict score / largest one among
 *                                       candidates (0 if all are 0)
 *   42 objective_gap                    objective_gap of the node (0 if
 *                                       there is no incumbent)
 *   43 has_incumbent                    1 if an incumbent exists, else 0
 *
 * Covering features, for problems whose constraints are covering rows
 * (sum of x_u over the vertices u of the row >= 1): the dominating set,
 * whose rows are the closed neighbourhoods, and the set cover, whose
 * vertices are the columns. They are 0 when the graph has no rows (the
 * MIS). Notation for the candidate v:
 *
 *   c_v    objective coefficient of v
 *   R      rows containing v
 *   open   rows of R without a vertex fixed to 1
 *   a_r    LP activity of row r: sum of x_u over its vertices
 *
 *   44 objective                        c_v / largest c_u over all vertices
 *   45 objective_relative               c_v / largest c_u among candidates
 *   46 objective_rank                   share of the candidates with a
 *                                       smaller c_v
 *   47 rows                             |R|
 *   48 open_rows                        |open|
 *   49 tight_rows                       rows r of open with a_r <= 1
 *                                       (within the tight tolerance)
 *   50 open_row_free_min                smallest number of free vertices
 *                                       in a row of open (0 if open is
 *                                       empty)
 *   51 open_row_free_mean               mean of the same over open
 *   52 open_row_share_max               largest x / a_r over open
 *                                       (0 if open is empty)
 *   53 open_row_share_mean              mean of x / a_r over open
 *   54 open_row_fractional_mean         mean number of candidates in the
 *                                       rows of open
 *   55 down_deficit                     sum over open of
 *                                       max(0, 1 - (a_r - x)): coverage
 *                                       lost at first order when x is set
 *                                       to 0
 *   56 down_deficit_rank                share of the candidates with a
 *                                       smaller down_deficit
 *   57 cost_per_open_row_rank           share of the candidates with a
 *                                       smaller objective / max(1,
 *                                       |open|), the ratio of the greedy
 *                                       set cover heuristic
 *
 * First-order estimates of the two children of the candidate, from the
 * covering rows (0 without them). C is the largest c_u over all
 * vertices; a free vertex can grow when its LP value is below 1; for a
 * row r of open, d_r = max(0, 1 - (a_r - x)) is the coverage it loses
 * when x is set to 0, and alt_r the cost of its cheapest free vertex
 * other than v that can grow (2 C when there is none). A vertex u is
 * made useless by v when it is free, x_u > 0 and every open row of u is
 * a row of v.
 *
 *   58 down_replacement_cost            sum over open of d_r alt_r / C
 *   59 down_net_change                  (sum of d_r alt_r - c_v x) / C:
 *                                       change of the objective when x is
 *                                       set to 0 and the lost coverage
 *                                       bought back
 *   60 down_dearest_row                 largest alt_r / c_v over the rows
 *                                       of open with d_r > 0 (0 if none)
 *   61 up_freed_cost                    sum of c_u x_u over the vertices
 *                                       made useless by v, / C
 *   62 up_net_change                    (c_v (1 - x) - sum of c_u x_u
 *                                       over them) / C: change of the
 *                                       objective when x is set to 1
 *   63 estimated_score                  max(down_net_change, e) *
 *                                       max(up_net_change, e), e = 1e-6,
 *                                       in the form of the strong
 *                                       branching score
 *   64 estimated_score_rank             share of the candidates with a
 *                                       smaller estimated_score
 *   65 lp_cost_share                    c_v x / sum of c_u x_u over all
 *                                       vertices (0 if the sum is 0)
 *   66 dominated                        1 if a free vertex u != v with
 *                                       c_u < c_v, or c_u = c_v and
 *                                       u < v, is in every row of open
 *                                       (1 when open is empty), else 0
 *
 * Features 15 to 17, 42 and 43 are the same for every candidate of a
 * node. Features 0 to 17 are feature set version 1, 18 to 29 version 2,
 * 30 to 43 version 3, 44 to 57 version 4 and 58 to 66 version 5: their
 * definition must not change, since models may use any subset of the
 * features.
 */

#define MIS_BRANCHING_FEATURE_SET_VERSION 5
#define MIS_BRANCHING_FEATURE_COUNT 67

/* Features computed from the graph alone: the first ones. The covering
 * features follow them. */
#define MIS_BRANCHING_GRAPH_FEATURE_COUNT 44

/* Smallest pseudo-cost gain used in pseudocost_score. */
#define MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON 1e-6

/* Tolerance used to decide that an edge constraint is tight. */
#define MIS_BRANCHING_FEATURE_TIGHT_TOLERANCE 1e-6

/*
 * Graph in compressed adjacency form: the neighbours of vertex v are
 * adjacency[adjacency_offsets[v]] ... adjacency[adjacency_offsets[v + 1] - 1],
 * sorted by increasing vertex id, without v itself and without duplicates.
 *
 * adjacency_matrix is optional (NULL for none): the same edges as a bit
 * matrix, MIS_ADJACENCY_MATRIX_ROW_BYTES(number_of_vertices) bytes per
 * vertex, bit (w % 8) of byte (w / 8) of row u set when u and w are
 * adjacent. The features test adjacency in it in constant time instead
 * of searching the lists, with the same results.
 */
typedef struct
{
    int number_of_vertices;
    const int* adjacency_offsets; /* number_of_vertices + 1 entries */
    const int* adjacency;
    const unsigned char* adjacency_matrix;

    /*
     * Covering rows, optional (number_of_rows = 0 for none): the vertices
     * of row r are row_vertices[row_offsets[r]] ...
     * row_vertices[row_offsets[r + 1] - 1], and the rows of vertex v are
     * vertex_rows[vertex_row_offsets[v]] ...
     * vertex_rows[vertex_row_offsets[v + 1] - 1], both without
     * duplicates. objective has one coefficient per vertex, all positive.
     */
    int number_of_rows;
    const int* row_offsets;        /* number_of_rows + 1 entries */
    const int* row_vertices;
    const int* vertex_row_offsets; /* number_of_vertices + 1 entries */
    const int* vertex_rows;
    const double* objective;
} MISFeatureGraph;

#define MIS_ADJACENCY_MATRIX_ROW_BYTES(n) (((n) + 7) / 8)

/*
 * One node, as the features see it.
 *
 * - vertex_states has one entry per vertex. Exactly the candidates must
 *   be in state MIS_VERTEX_FRACTIONAL.
 * - candidate_vertices, candidate_lp_values and candidate_histories have
 *   number_of_candidates entries; LP values are expressed on the vertex
 *   variable x_v and lie strictly between 0 and 1.
 * - objective_gap is given by MISbranchingObjectiveGap().
 */
typedef struct
{
    const MISVertexState* vertex_states;
    int node_depth;

    int number_of_candidates;
    const int* candidate_vertices;
    const double* candidate_lp_values;
    const MISCandidateHistory* candidate_histories;

    double objective_gap;
} MISBranchingNode;

/*
 * Distance between the LP objective of a node and the incumbent, from
 * the values recorded in a sample (SCIP's internal minimization space):
 * primal_bound - lp_objective, at least 0, or -1 without an incumbent.
 */
double MISbranchingObjectiveGap(
    double lp_objective,
    double primal_bound,
    int primal_bound_valid
);

/* Name of a feature, or NULL if the index is out of range. */
const char* MISbranchingFeatureName(int feature);

/* Number of doubles needed in the work array for a graph of n vertices. */
int MISbranchingFeatureWorkSize(int number_of_vertices);

/*
 * Computes the features of every candidate of one node.
 *
 * - work is a scratch array of MISbranchingFeatureWorkSize() doubles.
 * - features receives number_of_candidates rows of
 *   MIS_BRANCHING_FEATURE_COUNT values, one row per candidate, in the
 *   order of node->candidate_vertices.
 *
 * Returns 0 on success, and a non-zero value, without a usable result,
 * if the inputs are inconsistent or, with covering rows, if memory runs
 * out.
 */
int MIScomputeBranchingFeatures(
    const MISFeatureGraph* graph,
    const MISBranchingNode* node,
    double* work,
    double* features
);

/*
 * The same, computing at least the first count features: the blocks of
 * features that all lie at or beyond count (the covering features, 44 to
 * 57, and the estimates of the children, 58 to 66) are skipped and left at
 * 0. The features below count are those MIScomputeBranchingFeatures()
 * computes, bit for bit. A model only needs MISbranchingModelFeaturePrefix()
 * of them.
 */
int MIScomputeBranchingFeaturePrefix(
    const MISFeatureGraph* graph,
    const MISBranchingNode* node,
    double* work,
    double* features,
    int count
);

#ifdef __cplusplus
}
#endif

#endif
