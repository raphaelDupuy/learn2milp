#include "learning/MISBranchingFeatures.h"

#include <stddef.h>
#include <stdlib.h>

static const char* const FEATURE_NAMES[MIS_BRANCHING_FEATURE_COUNT] = {
    "lp_value",
    "fractionality",
    "degree",
    "free_degree",
    "fractional_degree",
    "neighbour_lp_sum",
    "neighbour_lp_max",
    "tight_edges",
    "up_mass_change",
    "neighbour_fractional_degree_sum",
    "fractional_triangles",
    "lp_value_times_neighbour_sum",
    "lp_value_relative",
    "neighbour_lp_sum_relative",
    "fractional_degree_relative",
    "node_depth",
    "candidate_fraction",
    "fixed_fraction",
    "two_hop_lp_sum",
    "neighbour_lp_min",
    "down_room",
    "blocked_neighbours",
    "clique_weight",
    "clique_size",
    "tight_cliques",
    "clique_weight_mean",
    "clique_weight_min",
    "lp_value_rank",
    "neighbour_lp_sum_rank",
    "up_mass_change_rank",
    "pseudocost_down",
    "pseudocost_up",
    "pseudocost_count_down",
    "pseudocost_count_up",
    "pseudocost_score",
    "pseudocost_score_relative",
    "pseudocost_score_rank",
    "inferences_down",
    "inferences_up",
    "cutoffs_down",
    "cutoffs_up",
    "conflict_score_relative",
    "objective_gap",
    "has_incumbent",
    "objective",
    "objective_relative",
    "objective_rank",
    "rows",
    "open_rows",
    "tight_rows",
    "open_row_free_min",
    "open_row_free_mean",
    "open_row_share_max",
    "open_row_share_mean",
    "open_row_fractional_mean",
    "down_deficit",
    "down_deficit_rank",
    "cost_per_open_row_rank",
    "down_replacement_cost",
    "down_net_change",
    "down_dearest_row",
    "up_freed_cost",
    "up_net_change",
    "estimated_score",
    "estimated_score_rank",
    "lp_cost_share",
    "dominated",
    "profit",
    "profit_relative",
    "profit_rank",
    "packing_rows",
    "profit_per_row_rank",
    "saturated_rows",
    "row_slack_min",
    "row_share_min",
    "row_share_mean",
    "row_fractional_mean",
    "up_lost_profit",
    "up_net_loss",
    "down_refill_profit",
    "down_net_loss",
    "packing_estimated_score",
    "packing_estimated_score_rank",
    "lp_profit_share"
};

enum
{
    F_LP_VALUE = 0,
    F_FRACTIONALITY,
    F_DEGREE,
    F_FREE_DEGREE,
    F_FRACTIONAL_DEGREE,
    F_NEIGHBOUR_LP_SUM,
    F_NEIGHBOUR_LP_MAX,
    F_TIGHT_EDGES,
    F_UP_MASS_CHANGE,
    F_NEIGHBOUR_FRACTIONAL_DEGREE_SUM,
    F_FRACTIONAL_TRIANGLES,
    F_LP_VALUE_TIMES_NEIGHBOUR_SUM,
    F_LP_VALUE_RELATIVE,
    F_NEIGHBOUR_LP_SUM_RELATIVE,
    F_FRACTIONAL_DEGREE_RELATIVE,
    F_NODE_DEPTH,
    F_CANDIDATE_FRACTION,
    F_FIXED_FRACTION,
    F_TWO_HOP_LP_SUM,
    F_NEIGHBOUR_LP_MIN,
    F_DOWN_ROOM,
    F_BLOCKED_NEIGHBOURS,
    F_CLIQUE_WEIGHT,
    F_CLIQUE_SIZE,
    F_TIGHT_CLIQUES,
    F_CLIQUE_WEIGHT_MEAN,
    F_CLIQUE_WEIGHT_MIN,
    F_LP_VALUE_RANK,
    F_NEIGHBOUR_LP_SUM_RANK,
    F_UP_MASS_CHANGE_RANK,
    F_PSEUDOCOST_DOWN,
    F_PSEUDOCOST_UP,
    F_PSEUDOCOST_COUNT_DOWN,
    F_PSEUDOCOST_COUNT_UP,
    F_PSEUDOCOST_SCORE,
    F_PSEUDOCOST_SCORE_RELATIVE,
    F_PSEUDOCOST_SCORE_RANK,
    F_INFERENCES_DOWN,
    F_INFERENCES_UP,
    F_CUTOFFS_DOWN,
    F_CUTOFFS_UP,
    F_CONFLICT_SCORE_RELATIVE,
    F_OBJECTIVE_GAP,
    F_HAS_INCUMBENT,
    F_OBJECTIVE,
    F_OBJECTIVE_RELATIVE,
    F_OBJECTIVE_RANK,
    F_ROWS,
    F_OPEN_ROWS,
    F_TIGHT_ROWS,
    F_OPEN_ROW_FREE_MIN,
    F_OPEN_ROW_FREE_MEAN,
    F_OPEN_ROW_SHARE_MAX,
    F_OPEN_ROW_SHARE_MEAN,
    F_OPEN_ROW_FRACTIONAL_MEAN,
    F_DOWN_DEFICIT,
    F_DOWN_DEFICIT_RANK,
    F_COST_PER_OPEN_ROW_RANK,
    F_DOWN_REPLACEMENT_COST,
    F_DOWN_NET_CHANGE,
    F_DOWN_DEAREST_ROW,
    F_UP_FREED_COST,
    F_UP_NET_CHANGE,
    F_ESTIMATED_SCORE,
    F_ESTIMATED_SCORE_RANK,
    F_LP_COST_SHARE,
    F_DOMINATED,
    F_PROFIT,
    F_PROFIT_RELATIVE,
    F_PROFIT_RANK,
    F_PACKING_ROWS,
    F_PROFIT_PER_ROW_RANK,
    F_SATURATED_ROWS,
    F_ROW_SLACK_MIN,
    F_ROW_SHARE_MIN,
    F_ROW_SHARE_MEAN,
    F_ROW_FRACTIONAL_MEAN,
    F_UP_LOST_PROFIT,
    F_UP_NET_LOSS,
    F_DOWN_REFILL_PROFIT,
    F_DOWN_NET_LOSS,
    F_PACKING_ESTIMATED_SCORE,
    F_PACKING_ESTIMATED_SCORE_RANK,
    F_LP_PROFIT_SHARE
};

/* Fails to compile when the indices and the counts disagree. */
typedef char feature_indices_match_counts[
    (F_PROFIT == MIS_BRANCHING_COVERING_FEATURE_END
        && F_LP_PROFIT_SHARE + 1 == MIS_BRANCHING_FEATURE_COUNT) ? 1 : -1];

double MISbranchingObjectiveGap(
    double lp_objective,
    double primal_bound,
    int primal_bound_valid
)
{
    double gap;

    if( !primal_bound_valid )
        return -1.0;

    gap = primal_bound - lp_objective;

    return (gap > 0.0) ? gap : 0.0;
}

const char* MISbranchingFeatureName(int feature)
{
    if( feature < 0 || feature >= MIS_BRANCHING_FEATURE_COUNT )
        return NULL;

    return FEATURE_NAMES[feature];
}

int MISbranchingFeatureWorkSize(int number_of_vertices)
{
    /* Per vertex: LP value, fractional degree, neighbour LP sum, the two
     * largest neighbour LP values, and two lists used to grow cliques. */
    return number_of_vertices > 0 ? 7 * number_of_vertices : 0;
}

/* Whether u and w are adjacent: in the bit matrix when the graph has one,
 * else by binary search in the sorted list of u. */
static
int areAdjacent(
    const MISFeatureGraph* graph,
    int u,
    int w
)
{
    int low;
    int high;

    if( graph->adjacency_matrix != NULL )
    {
        const unsigned char* row = graph->adjacency_matrix
            + (size_t)u * MIS_ADJACENCY_MATRIX_ROW_BYTES(graph->number_of_vertices);

        return (row[w >> 3] >> (w & 7)) & 1;
    }

    low = graph->adjacency_offsets[u];
    high = graph->adjacency_offsets[u + 1] - 1;

    while( low <= high )
    {
        const int middle = low + (high - low) / 2;
        const int neighbour = graph->adjacency[middle];

        if( neighbour == w )
            return 1;

        if( neighbour < w )
            low = middle + 1;
        else
            high = middle - 1;
    }

    return 0;
}

/*
 * LP weight and size of a clique containing the candidate and one of its
 * fractional neighbours, grown greedily. ordered holds the fractional
 * neighbours of the candidate by decreasing LP value; the clique starts
 * with ordered[seed], then takes, in the order of the list, every other
 * vertex that is adjacent to all its members. The candidate itself is
 * counted in both results.
 */
static
double growClique(
    const MISFeatureGraph* graph,
    const double* lp_values,
    double candidate_value,
    const double* ordered,
    int number_of_ordered,
    int seed,
    double* members,
    int* size
)
{
    double weight = candidate_value;
    int count = 0;
    int i;
    int m;

    members[count++] = ordered[seed];
    weight += lp_values[(int)ordered[seed]];

    for( i = 0; i < number_of_ordered; ++i )
    {
        const int vertex = (int)ordered[i];
        int adjacent = (i != seed);

        for( m = 0; adjacent && m < count; ++m )
            adjacent = areAdjacent(graph, (int)members[m], vertex);

        if( adjacent )
        {
            members[count++] = ordered[i];
            weight += lp_values[vertex];
        }
    }

    *size = count + 1;

    return weight;
}

static
int isFreeState(MISVertexState state)
{
    return state == MIS_VERTEX_FREE_LP_ZERO
        || state == MIS_VERTEX_FREE_LP_ONE
        || state == MIS_VERTEX_FRACTIONAL;
}


/* Whether the covering rows of the graph are consistent. */
static
int coveringRowsValid(const MISFeatureGraph* graph)
{
    const int n = graph->number_of_vertices;
    int r;
    int v;
    int k;

    if( graph->number_of_rows < 0 )
        return 0;

    if( graph->number_of_rows == 0 )
        return 1;

    if( graph->row_offsets == NULL || graph->row_vertices == NULL
        || graph->vertex_row_offsets == NULL || graph->vertex_rows == NULL
        || graph->objective == NULL )
        return 0;

    for( r = 0; r < graph->number_of_rows; ++r )
    {
        if( graph->row_offsets[r + 1] < graph->row_offsets[r] )
            return 0;

        for( k = graph->row_offsets[r]; k < graph->row_offsets[r + 1]; ++k )
        {
            if( graph->row_vertices[k] < 0 || graph->row_vertices[k] >= n )
                return 0;
        }
    }

    for( v = 0; v < n; ++v )
    {
        if( graph->vertex_row_offsets[v + 1] < graph->vertex_row_offsets[v]
            || !(graph->objective[v] > 0.0) )
            return 0;

        for( k = graph->vertex_row_offsets[v]; k < graph->vertex_row_offsets[v + 1]; ++k )
        {
            if( graph->vertex_rows[k] < 0
                || graph->vertex_rows[k] >= graph->number_of_rows )
                return 0;
        }
    }

    return 1;
}

/* Share of the candidates whose value in column feature is smaller. */
static
void rankColumn(
    double* features,
    int number_of_candidates,
    int feature,
    int rank_feature
)
{
    int c;
    int other;

    for( c = 0; c < number_of_candidates; ++c )
    {
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;
        int smaller = 0;

        for( other = 0; other < number_of_candidates; ++other )
        {
            if( features[(size_t)other * MIS_BRANCHING_FEATURE_COUNT + feature]
                < row[feature] )
                ++smaller;
        }

        row[rank_feature] = (double)smaller / (double)number_of_candidates;
    }
}

/* Objective over open rows (at least one) of a candidate's features. */
static
double greedyRatio(const double* row)
{
    return row[F_OBJECTIVE] / (row[F_OPEN_ROWS] > 1.0 ? row[F_OPEN_ROWS] : 1.0);
}


/*
 * First-order estimates of the two children of every candidate (features
 * 58 to 66), from the covering rows. max_objective is the largest
 * objective coefficient; activity, open and free_count are the LP
 * activity, openness and free vertices of every row. Returns 0, or 1 if
 * memory runs out.
 */
static
int computeBranchEstimates(
    const MISFeatureGraph* graph,
    const MISBranchingNode* node,
    const double* lp_values,
    double max_objective,
    const double* activity,
    const int* open,
    const int* free_count,
    double* features
)
{
    const MISVertexState* states = node->vertex_states;
    const double* cost = graph->objective;
    const double tolerance = MIS_BRANCHING_FEATURE_TIGHT_TOLERANCE;
    const int n = graph->number_of_vertices;
    const int rows = graph->number_of_rows;
    const int number_of_candidates = node->number_of_candidates;
    const int entries = graph->row_offsets[rows];
    double lp_cost = 0.0;
    double* cheapest_cost;
    double* second_cost;
    int* cheapest;
    int* positive_offsets;
    int* positive;
    int* row_stamp;
    int* open_count;
    int* shared;
    int* stamp;
    int* touched;
    void* memory;
    int c;
    int r;
    int v;

    memory = malloc((size_t)rows * (2 * sizeof(double) + 3 * sizeof(int))
        + sizeof(int) + (size_t)entries * sizeof(int) + (size_t)n * 4 * sizeof(int) + 1);

    if( memory == NULL )
        return 1;

    cheapest_cost = (double*)memory;
    second_cost = cheapest_cost + rows;
    cheapest = (int*)(second_cost + rows);
    row_stamp = cheapest + rows;
    positive_offsets = row_stamp + rows;
    positive = positive_offsets + rows + 1;
    open_count = positive + entries;
    shared = open_count + n;
    stamp = shared + n;
    touched = stamp + n;

    for( v = 0; v < n; ++v )
    {
        stamp[v] = -1;
        open_count[v] = 0;
        lp_cost += cost[v] * lp_values[v];
    }

    /* Per row: its two cheapest free vertices whose LP value can still
     * grow, and the list of its free vertices positive in the LP, in row
     * order. Per vertex: its open rows. */
    positive_offsets[0] = 0;

    for( r = 0; r < rows; ++r )
    {
        int k;

        cheapest[r] = -1;
        cheapest_cost[r] = -1.0;
        second_cost[r] = -1.0;
        row_stamp[r] = -1;
        positive_offsets[r + 1] = positive_offsets[r];

        for( k = graph->row_offsets[r]; k < graph->row_offsets[r + 1]; ++k )
        {
            const int u = graph->row_vertices[k];

            if( !isFreeState(states[u]) )
                continue;

            open_count[u] += open[r];

            if( lp_values[u] > tolerance )
                positive[positive_offsets[r + 1]++] = u;

            if( lp_values[u] < 1.0 - tolerance )
            {
                if( cheapest[r] < 0 || cost[u] < cheapest_cost[r] )
                {
                    second_cost[r] = cheapest_cost[r];
                    cheapest_cost[r] = cost[u];
                    cheapest[r] = u;
                }
                else if( second_cost[r] < 0.0 || cost[u] < second_cost[r] )
                    second_cost[r] = cost[u];
            }
        }
    }

    for( c = 0; c < number_of_candidates; ++c )
    {
        const int vertex = node->candidate_vertices[c];
        const double value = lp_values[vertex];
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;
        double replacement = 0.0;
        double dearest = 0.0;
        double freed = 0.0;
        int open_rows = 0;
        int probe = -1;
        int number_touched = 0;
        int dominated = 0;
        int k;
        int t;

        /* One pass over the rows of the candidate: the coverage lost at 0,
         * its open rows marked, and, for every other vertex positive in the
         * LP met in them, how many open rows it shares with the candidate
         * (touched lists them in the order they are met). */
        for( k = graph->vertex_row_offsets[vertex]; k < graph->vertex_row_offsets[vertex + 1]; ++k )
        {
            int i;

            r = graph->vertex_rows[k];

            for( i = positive_offsets[r]; i < positive_offsets[r + 1]; ++i )
            {
                const int u = positive[i];

                if( u == vertex )
                    continue;

                if( stamp[u] != c )
                {
                    stamp[u] = c;
                    shared[u] = 0;
                    touched[number_touched++] = u;
                }

                shared[u] += open[r];
            }

            if( !open[r] )
                continue;

            ++open_rows;
            row_stamp[r] = c;

            /* The open row with the fewest free vertices. */
            if( probe < 0 || free_count[r] < free_count[probe] )
                probe = r;

            /* Coverage lost when the candidate goes to 0, bought back from
             * the cheapest other vertex that can grow (twice the largest
             * cost when there is none). */
            {
                const double deficit = 1.0 - (activity[r] - value);

                if( deficit > 0.0 )
                {
                    double alternative = (cheapest[r] == vertex) ? second_cost[r] : cheapest_cost[r];

                    if( alternative < 0.0 )
                        alternative = 2.0 * max_objective;

                    replacement += deficit * alternative;

                    if( alternative / cost[vertex] > dearest )
                        dearest = alternative / cost[vertex];
                }
            }
        }

        /* Vertices made useless by the candidate at 1: positive in the LP,
         * every open row of theirs is a row of the candidate. */
        for( t = 0; t < number_touched; ++t )
        {
            const int u = touched[t];

            if( shared[u] == open_count[u] )
                freed += cost[u] * lp_values[u];
        }

        /* Dominated: a cheaper free vertex (or as cheap, of smaller index)
         * is in every open row of the candidate, so in the probe row. */
        if( open_rows == 0 )
            dominated = 1;
        else
        {
            int i;

            for( i = graph->row_offsets[probe]; !dominated && i < graph->row_offsets[probe + 1]; ++i )
            {
                const int u = graph->row_vertices[i];
                int common = 0;
                int m;

                if( u == vertex || !isFreeState(states[u])
                    || cost[u] > cost[vertex] || (cost[u] == cost[vertex] && u > vertex)
                    || open_count[u] < open_rows )
                    continue;

                for( m = graph->vertex_row_offsets[u]; m < graph->vertex_row_offsets[u + 1]; ++m )
                    common += (row_stamp[graph->vertex_rows[m]] == c);

                dominated = (common == open_rows);
            }
        }

        row[F_DOWN_REPLACEMENT_COST] = replacement / max_objective;
        row[F_DOWN_NET_CHANGE] = (replacement - cost[vertex] * value) / max_objective;
        row[F_DOWN_DEAREST_ROW] = dearest;
        row[F_UP_FREED_COST] = freed / max_objective;
        row[F_UP_NET_CHANGE] = (cost[vertex] * (1.0 - value) - freed) / max_objective;
        row[F_ESTIMATED_SCORE] =
            (row[F_DOWN_NET_CHANGE] > MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON
                ? row[F_DOWN_NET_CHANGE] : MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON)
            * (row[F_UP_NET_CHANGE] > MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON
                ? row[F_UP_NET_CHANGE] : MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON);
        row[F_LP_COST_SHARE] = (lp_cost > 0.0) ? cost[vertex] * value / lp_cost : 0.0;
        row[F_DOMINATED] = (double)dominated;
    }

    rankColumn(features, number_of_candidates, F_ESTIMATED_SCORE, F_ESTIMATED_SCORE_RANK);

    free(memory);
    return 0;
}

/* Profit over rows (at least one) of a candidate's features. */
static
double packingGreedyRatio(const double* row)
{
    return row[F_PROFIT] / (row[F_PACKING_ROWS] > 1.0 ? row[F_PACKING_ROWS] : 1.0);
}

/* Packing features (67 to 83) of every candidate, from the LP value of
 * every vertex; 0 without packing rows or with count <= 67. Returns 0, or
 * 1 if memory runs out. */
static
int computePackingFeatures(
    const MISFeatureGraph* graph,
    const MISBranchingNode* node,
    const double* lp_values,
    double* features,
    int count
)
{
    const MISVertexState* states = node->vertex_states;
    const double* price = graph->objective;
    const double tolerance = MIS_BRANCHING_FEATURE_TIGHT_TOLERANCE;
    const int number_of_candidates = node->number_of_candidates;
    const int rows = graph->number_of_rows;
    const int n = graph->number_of_vertices;
    double max_price = 0.0;
    double max_candidate_price = 0.0;
    double lp_profit = 0.0;
    double* activity;
    int* fractional_count;
    int* row_stamp;
    void* memory;
    int c;
    int r;
    int v;
    int f;

    if( graph->number_of_rows == 0 || !graph->rows_are_packing
        || count <= MIS_BRANCHING_COVERING_FEATURE_END )
    {
        for( c = 0; c < number_of_candidates; ++c )
        {
            double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;

            for( f = MIS_BRANCHING_COVERING_FEATURE_END; f < MIS_BRANCHING_FEATURE_COUNT; ++f )
                row[f] = 0.0;
        }

        return 0;
    }

    for( v = 0; v < n; ++v )
    {
        if( price[v] > max_price )
            max_price = price[v];

        lp_profit += price[v] * lp_values[v];
    }

    memory = malloc((size_t)rows * (sizeof(double) + 2 * sizeof(int)) + 1);

    if( memory == NULL )
        return 1;

    activity = (double*)memory;
    fractional_count = (int*)(activity + rows);
    row_stamp = fractional_count + rows;

    /* Per row, once per node: LP activity and candidates. */
    for( r = 0; r < rows; ++r )
    {
        int i;

        activity[r] = 0.0;
        fractional_count[r] = 0;
        row_stamp[r] = -1;

        for( i = graph->row_offsets[r]; i < graph->row_offsets[r + 1]; ++i )
        {
            const int u = graph->row_vertices[i];

            activity[r] += lp_values[u];

            if( states[u] == MIS_VERTEX_FRACTIONAL )
                ++fractional_count[r];
        }
    }

    for( c = 0; c < number_of_candidates; ++c )
    {
        const double p = price[node->candidate_vertices[c]];

        if( p > max_candidate_price )
            max_candidate_price = p;
    }

    for( c = 0; c < number_of_candidates; ++c )
    {
        const int vertex = node->candidate_vertices[c];
        const double value = lp_values[vertex];
        const double p = price[vertex];
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;
        double slack_min = 0.0;
        double share_min = 0.0;
        double share_sum = 0.0;
        double fractional_sum = 0.0;
        double lost = 0.0;
        double refill = 0.0;
        int saturated = 0;
        int number_of_rows = 0;
        int k;
        int e;

        for( k = graph->vertex_row_offsets[vertex]; k < graph->vertex_row_offsets[vertex + 1]; ++k )
        {
            const int s = graph->vertex_rows[k];
            const double slack = 1.0 - activity[s];
            const double positive_slack = (slack > 0.0) ? slack : 0.0;
            /* The candidate is in the row, so the activity is positive. */
            const double share = value / activity[s];

            row_stamp[s] = c;

            if( number_of_rows == 0 || positive_slack < slack_min )
                slack_min = positive_slack;

            if( number_of_rows == 0 || share < share_min )
                share_min = share;

            ++number_of_rows;
            share_sum += share;
            fractional_sum += fractional_count[s];

            if( activity[s] >= 1.0 - tolerance )
                ++saturated;
        }

        /* Neighbours: the profit lost when the candidate goes to 1, and
         * the best single refill when it goes to 0. */
        for( e = graph->adjacency_offsets[vertex]; e < graph->adjacency_offsets[vertex + 1]; ++e )
        {
            const int u = graph->adjacency[e];
            double room;
            int m;

            lost += price[u] * lp_values[u];

            if( !isFreeState(states[u]) || lp_values[u] >= 1.0 - tolerance )
                continue;

            room = 1.0 - lp_values[u];

            for( m = graph->vertex_row_offsets[u]; m < graph->vertex_row_offsets[u + 1]; ++m )
            {
                const int s = graph->vertex_rows[m];
                const double row_room = 1.0 - activity[s] + (row_stamp[s] == c ? value : 0.0);

                if( row_room < room )
                    room = row_room;
            }

            if( room > 0.0 && price[u] * room > refill )
                refill = price[u] * room;
        }

        row[F_PROFIT] = p / max_price;
        row[F_PROFIT_RELATIVE] = p / max_candidate_price;
        row[F_PACKING_ROWS] = (double)number_of_rows;
        row[F_SATURATED_ROWS] = (double)saturated;
        row[F_ROW_SLACK_MIN] = slack_min;
        row[F_ROW_SHARE_MIN] = share_min;
        row[F_ROW_SHARE_MEAN] = (number_of_rows > 0) ? share_sum / number_of_rows : 0.0;
        row[F_ROW_FRACTIONAL_MEAN] =
            (number_of_rows > 0) ? fractional_sum / number_of_rows : 0.0;
        row[F_UP_LOST_PROFIT] = lost / max_price;
        row[F_UP_NET_LOSS] = (lost - p * (1.0 - value)) / max_price;
        row[F_DOWN_REFILL_PROFIT] = refill / max_price;
        row[F_DOWN_NET_LOSS] = (p * value - refill) / max_price;
        row[F_PACKING_ESTIMATED_SCORE] =
            (row[F_DOWN_NET_LOSS] > MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON
                ? row[F_DOWN_NET_LOSS] : MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON)
            * (row[F_UP_NET_LOSS] > MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON
                ? row[F_UP_NET_LOSS] : MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON);
        row[F_LP_PROFIT_SHARE] = (lp_profit > 0.0) ? p * value / lp_profit : 0.0;
    }

    rankColumn(features, number_of_candidates, F_PROFIT, F_PROFIT_RANK);
    rankColumn(features, number_of_candidates, F_PACKING_ESTIMATED_SCORE,
        F_PACKING_ESTIMATED_SCORE_RANK);

    for( c = 0; c < number_of_candidates; ++c )
    {
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;
        const double ratio = packingGreedyRatio(row);
        int smaller = 0;
        int other;

        for( other = 0; other < number_of_candidates; ++other )
        {
            if( packingGreedyRatio(features + (size_t)other * MIS_BRANCHING_FEATURE_COUNT)
                < ratio )
                ++smaller;
        }

        row[F_PROFIT_PER_ROW_RANK] = (double)smaller / (double)number_of_candidates;
    }

    free(memory);
    return 0;
}

/* Covering features (44 to 66) of every candidate, from the LP value of
 * every vertex; with count <= 58, the estimates of the children (58 to 66)
 * are not computed and left at 0. Returns 0, or 1 if memory runs out. */
static
int computeCoveringFeatures(
    const MISFeatureGraph* graph,
    const MISBranchingNode* node,
    const double* lp_values,
    double* features,
    int count
)
{
    const MISVertexState* states = node->vertex_states;
    const int number_of_candidates = node->number_of_candidates;
    const int rows = graph->number_of_rows;
    double max_objective = 0.0;
    double max_candidate_objective = 0.0;
    double* activity;
    int* open;
    int* free_count;
    int* fractional_count;
    void* memory;
    int result = 0;
    int c;
    int r;
    int v;
    int f;

    if( graph->number_of_rows == 0 || graph->rows_are_packing
        || count <= MIS_BRANCHING_GRAPH_FEATURE_COUNT )
    {
        for( c = 0; c < number_of_candidates; ++c )
        {
            double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;

            for( f = MIS_BRANCHING_GRAPH_FEATURE_COUNT; f < MIS_BRANCHING_COVERING_FEATURE_END; ++f )
                row[f] = 0.0;
        }

        return 0;
    }

    for( v = 0; v < graph->number_of_vertices; ++v )
    {
        if( graph->objective[v] > max_objective )
            max_objective = graph->objective[v];
    }

    memory = malloc((size_t)rows * (sizeof(double) + 3 * sizeof(int)) + 1);

    if( memory == NULL )
        return 1;

    activity = (double*)memory;
    open = (int*)(activity + rows);
    free_count = open + rows;
    fractional_count = free_count + rows;

    /* Per row, once per node: LP activity, whether it is open (no vertex
     * fixed to 1), free and fractional vertices. */
    for( r = 0; r < rows; ++r )
    {
        int i;

        activity[r] = 0.0;
        open[r] = 1;
        free_count[r] = 0;
        fractional_count[r] = 0;

        for( i = graph->row_offsets[r]; i < graph->row_offsets[r + 1]; ++i )
        {
            const int u = graph->row_vertices[i];

            activity[r] += lp_values[u];

            if( states[u] == MIS_VERTEX_FIXED_ONE )
                open[r] = 0;
            else if( isFreeState(states[u]) )
                ++free_count[r];

            if( states[u] == MIS_VERTEX_FRACTIONAL )
                ++fractional_count[r];
        }
    }

    for( c = 0; c < number_of_candidates; ++c )
    {
        const double cost = graph->objective[node->candidate_vertices[c]];

        if( cost > max_candidate_objective )
            max_candidate_objective = cost;
    }

    for( c = 0; c < number_of_candidates; ++c )
    {
        const int vertex = node->candidate_vertices[c];
        const double value = lp_values[vertex];
        const double cost = graph->objective[vertex];
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;
        double free_sum = 0.0;
        double share_sum = 0.0;
        double share_max = 0.0;
        double fractional_sum = 0.0;
        double deficit = 0.0;
        int free_min = 0;
        int open_rows = 0;
        int tight_rows = 0;
        int k;

        for( k = graph->vertex_row_offsets[vertex];
             k < graph->vertex_row_offsets[vertex + 1];
             ++k )
        {
            const int s = graph->vertex_rows[k];

            if( !open[s] )
                continue;

            ++open_rows;

            if( activity[s] <= 1.0 + MIS_BRANCHING_FEATURE_TIGHT_TOLERANCE )
                ++tight_rows;

            if( open_rows == 1 || free_count[s] < free_min )
                free_min = free_count[s];

            free_sum += free_count[s];
            fractional_sum += fractional_count[s];

            /* The candidate is in the row, so the activity is positive. */
            {
                const double share = value / activity[s];

                share_sum += share;

                if( share > share_max )
                    share_max = share;
            }

            if( 1.0 - (activity[s] - value) > 0.0 )
                deficit += 1.0 - (activity[s] - value);
        }

        row[F_OBJECTIVE] = cost / max_objective;
        row[F_OBJECTIVE_RELATIVE] = cost / max_candidate_objective;
        row[F_ROWS] = (double)(graph->vertex_row_offsets[vertex + 1]
            - graph->vertex_row_offsets[vertex]);
        row[F_OPEN_ROWS] = (double)open_rows;
        row[F_TIGHT_ROWS] = (double)tight_rows;
        row[F_OPEN_ROW_FREE_MIN] = (double)free_min;
        row[F_OPEN_ROW_FREE_MEAN] = (open_rows > 0) ? free_sum / open_rows : 0.0;
        row[F_OPEN_ROW_SHARE_MAX] = share_max;
        row[F_OPEN_ROW_SHARE_MEAN] = (open_rows > 0) ? share_sum / open_rows : 0.0;
        row[F_OPEN_ROW_FRACTIONAL_MEAN] =
            (open_rows > 0) ? fractional_sum / open_rows : 0.0;
        row[F_DOWN_DEFICIT] = deficit;
    }

    rankColumn(features, number_of_candidates, F_OBJECTIVE, F_OBJECTIVE_RANK);
    rankColumn(features, number_of_candidates, F_DOWN_DEFICIT, F_DOWN_DEFICIT_RANK);

    /* Rank of the ratio of the greedy heuristic, recomputed from the
     * objective and the open rows of every candidate. */
    for( c = 0; c < number_of_candidates; ++c )
    {
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;
        const double ratio = greedyRatio(row);
        int smaller = 0;
        int other;

        for( other = 0; other < number_of_candidates; ++other )
        {
            if( greedyRatio(features + (size_t)other * MIS_BRANCHING_FEATURE_COUNT)
                < ratio )
                ++smaller;
        }

        row[F_COST_PER_OPEN_ROW_RANK] = (double)smaller / (double)number_of_candidates;
    }

    if( count <= F_DOWN_REPLACEMENT_COST )
    {
        for( c = 0; c < number_of_candidates; ++c )
        {
            double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;

            for( f = F_DOWN_REPLACEMENT_COST; f < MIS_BRANCHING_COVERING_FEATURE_END; ++f )
                row[f] = 0.0;
        }
    }
    else
        result = computeBranchEstimates(graph, node, lp_values, max_objective,
            activity, open, free_count, features);

    free(memory);
    return result;
}

int MIScomputeBranchingFeatures(
    const MISFeatureGraph* graph,
    const MISBranchingNode* node,
    double* work,
    double* features
)
{
    return MIScomputeBranchingFeaturePrefix(graph, node, work, features, MIS_BRANCHING_FEATURE_COUNT);
}

int MIScomputeBranchingFeaturePrefix(
    const MISFeatureGraph* graph,
    const MISBranchingNode* node,
    double* work,
    double* features,
    int count
)
{
    const MISVertexState* vertex_states;
    const int* candidate_vertices;
    const double* candidate_lp_values;
    const MISCandidateHistory* candidate_histories;
    int node_depth;
    int number_of_candidates;
    double max_pseudocost_score = 0.0;
    double max_conflict_score = 0.0;
    double* lp_values;
    double* fractional_degrees;
    double* neighbour_sums;
    double* largest;
    double* second_largest;
    double* ordered;
    double* members;
    double max_lp_value = 0.0;
    double max_neighbour_lp_sum = 0.0;
    double max_fractional_degree = 0.0;
    double candidate_fraction;
    double fixed_fraction;
    int number_of_fractional = 0;
    int number_of_fixed = 0;
    int n;
    int v;
    int c;
    int e;

    if( graph == NULL || node == NULL || node->number_of_candidates < 0 )
        return 1;

    vertex_states = node->vertex_states;
    candidate_vertices = node->candidate_vertices;
    candidate_lp_values = node->candidate_lp_values;
    candidate_histories = node->candidate_histories;
    node_depth = node->node_depth;
    number_of_candidates = node->number_of_candidates;

    n = graph->number_of_vertices;

    if( n < 0 )
        return 1;

    if( n > 0
        && (graph->adjacency_offsets == NULL || vertex_states == NULL
            || work == NULL) )
        return 1;

    if( number_of_candidates > 0
        && (candidate_vertices == NULL || candidate_lp_values == NULL
            || candidate_histories == NULL || features == NULL) )
        return 1;

    if( !coveringRowsValid(graph) )
        return 1;

    lp_values = work;
    fractional_degrees = (n > 0) ? work + n : work;
    neighbour_sums = (n > 0) ? work + 2 * n : work;
    largest = (n > 0) ? work + 3 * n : work;
    second_largest = (n > 0) ? work + 4 * n : work;
    ordered = (n > 0) ? work + 5 * n : work;
    members = (n > 0) ? work + 6 * n : work;

    /* LP value of every vertex, from its state. Fractional vertices get
     * a negative marker until their candidate provides the value. */
    for( v = 0; v < n; ++v )
    {
        switch( vertex_states[v] )
        {
        case MIS_VERTEX_FIXED_ZERO:
        case MIS_VERTEX_FREE_LP_ZERO:
            lp_values[v] = 0.0;
            break;

        case MIS_VERTEX_FIXED_ONE:
        case MIS_VERTEX_FREE_LP_ONE:
            lp_values[v] = 1.0;
            break;

        case MIS_VERTEX_FRACTIONAL:
            lp_values[v] = -1.0;
            ++number_of_fractional;
            break;

        default:
            /* Unknown state: the features are not defined. */
            return 1;
        }

        if( vertex_states[v] == MIS_VERTEX_FIXED_ZERO
            || vertex_states[v] == MIS_VERTEX_FIXED_ONE )
            ++number_of_fixed;
    }

    /* The candidates must be exactly the fractional vertices. */
    if( number_of_fractional != number_of_candidates )
        return 1;

    for( c = 0; c < number_of_candidates; ++c )
    {
        const int vertex = candidate_vertices[c];
        const double value = candidate_lp_values[c];

        if( vertex < 0 || vertex >= n
            || vertex_states[vertex] != MIS_VERTEX_FRACTIONAL
            || lp_values[vertex] >= 0.0
            || !(value > 0.0 && value < 1.0) )
            return 1;

        lp_values[vertex] = value;
    }

    /* Fractional degree of every vertex. */
    for( v = 0; v < n; ++v )
    {
        int count = 0;

        for( e = graph->adjacency_offsets[v];
             e < graph->adjacency_offsets[v + 1];
             ++e )
        {
            const int neighbour = graph->adjacency[e];

            if( neighbour < 0 || neighbour >= n || neighbour == v )
                return 1;

            if( vertex_states[neighbour] == MIS_VERTEX_FRACTIONAL )
                ++count;
        }

        fractional_degrees[v] = (double)count;
    }

    /* Without candidates there is nothing to compute (and n may be 0). */
    if( number_of_candidates == 0 )
        return 0;

    /* LP values around every vertex: their sum and the two largest. */
    for( v = 0; v < n; ++v )
    {
        double sum = 0.0;
        double first_value = 0.0;
        double second_value = 0.0;

        for( e = graph->adjacency_offsets[v];
             e < graph->adjacency_offsets[v + 1];
             ++e )
        {
            const double value = lp_values[graph->adjacency[e]];

            sum += value;

            if( value > first_value )
            {
                second_value = first_value;
                first_value = value;
            }
            else if( value > second_value )
                second_value = value;
        }

        neighbour_sums[v] = sum;
        largest[v] = first_value;
        second_largest[v] = second_value;
    }

    candidate_fraction = (double)number_of_candidates / (double)n;
    fixed_fraction = (double)number_of_fixed / (double)n;

    /* Features that only depend on the candidate and its neighbourhood. */
    for( c = 0; c < number_of_candidates; ++c )
    {
        const int vertex = candidate_vertices[c];
        const int first = graph->adjacency_offsets[vertex];
        const int last = graph->adjacency_offsets[vertex + 1];
        const double value = lp_values[vertex];
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;
        double neighbour_lp_sum = 0.0;
        double neighbour_lp_max = 0.0;
        double neighbour_fractional_degree_sum = 0.0;
        double two_hop_lp_sum = 0.0;
        double neighbour_lp_min = 1.0;
        double down_room = 0.0;
        double clique_weight = value;
        double clique_weight_sum = 0.0;
        double clique_weight_min = value;
        int free_degree = 0;
        int tight_edges = 0;
        int triangles = 0;
        int blocked_neighbours = 0;
        int number_of_ordered = 0;
        int clique_size = 1;
        int tight_cliques = 0;
        int f;

        for( e = first; e < last; ++e )
        {
            const int neighbour = graph->adjacency[e];
            const double neighbour_value = lp_values[neighbour];

            neighbour_lp_sum += neighbour_value;
            two_hop_lp_sum += neighbour_sums[neighbour];

            if( neighbour_value > neighbour_lp_max )
                neighbour_lp_max = neighbour_value;

            if( isFreeState(vertex_states[neighbour]) )
            {
                /* Largest LP value around the neighbour, the candidate
                 * excluded: it bounds how much the neighbour can grow
                 * when the candidate is set to 0. */
                const double others =
                    (value >= largest[neighbour])
                    ? second_largest[neighbour] : largest[neighbour];
                const double room = 1.0 - neighbour_value - others;

                if( room > 0.0 )
                    down_room += room;

                if( value > others )
                    ++blocked_neighbours;

                ++free_degree;

                if( neighbour_value + value
                    >= 1.0 - MIS_BRANCHING_FEATURE_TIGHT_TOLERANCE )
                    ++tight_edges;
            }

            if( vertex_states[neighbour] == MIS_VERTEX_FRACTIONAL )
            {
                int position = number_of_ordered++;

                /* Insert by decreasing LP value; ties keep the vertex
                 * order of the adjacency list. */
                while( position > 0
                    && lp_values[(int)ordered[position - 1]]
                        < neighbour_value )
                {
                    ordered[position] = ordered[position - 1];
                    --position;
                }

                ordered[position] = (double)neighbour;

                if( neighbour_value < neighbour_lp_min )
                    neighbour_lp_min = neighbour_value;

                neighbour_fractional_degree_sum +=
                    fractional_degrees[neighbour];
            }
        }

        /* Edges between two fractional neighbours, each counted once:
         * every pair of the list is tested, f^2 / 2 tests instead of one
         * per fractional neighbour and neighbour. */
        for( f = 0; f < number_of_ordered; ++f )
        {
            int g;

            for( g = f + 1; g < number_of_ordered; ++g )
            {
                if( areAdjacent(graph, (int)ordered[f], (int)ordered[g]) )
                    ++triangles;
            }
        }

        /* Cliques through the candidate, one per fractional neighbour:
         * a clique whose LP values add up to 1 is a tight clique
         * inequality, whether or not the solver separated it. */
        for( f = 0; f < number_of_ordered; ++f )
        {
            int size;
            const double weight = growClique(
                graph, lp_values, value, ordered, number_of_ordered, f,
                members, &size
            );

            if( f == 0 )
            {
                clique_weight = weight;
                clique_weight_min = weight;
                clique_size = size;
            }

            if( weight < clique_weight_min )
                clique_weight_min = weight;

            if( weight >= 1.0 - MIS_BRANCHING_FEATURE_TIGHT_TOLERANCE )
                ++tight_cliques;

            clique_weight_sum += weight;
        }

        row[F_TWO_HOP_LP_SUM] = two_hop_lp_sum;
        row[F_NEIGHBOUR_LP_MIN] = neighbour_lp_min;
        row[F_DOWN_ROOM] = down_room;
        row[F_BLOCKED_NEIGHBOURS] = (double)blocked_neighbours;
        row[F_CLIQUE_WEIGHT] = clique_weight;
        row[F_CLIQUE_SIZE] = (double)clique_size;
        row[F_TIGHT_CLIQUES] = (double)tight_cliques;
        row[F_CLIQUE_WEIGHT_MEAN] =
            (number_of_ordered > 0)
            ? clique_weight_sum / (double)number_of_ordered : value;
        row[F_CLIQUE_WEIGHT_MIN] = clique_weight_min;

        {
            const MISCandidateHistory* history = &candidate_histories[c];
            double down_gain = history->pseudocost_down * value;
            double up_gain = history->pseudocost_up * (1.0 - value);

            if( !(down_gain > MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON) )
                down_gain = MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON;

            if( !(up_gain > MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON) )
                up_gain = MIS_BRANCHING_FEATURE_PSEUDOCOST_EPSILON;

            row[F_PSEUDOCOST_DOWN] = history->pseudocost_down;
            row[F_PSEUDOCOST_UP] = history->pseudocost_up;
            row[F_PSEUDOCOST_COUNT_DOWN] = history->pseudocost_count_down;
            row[F_PSEUDOCOST_COUNT_UP] = history->pseudocost_count_up;
            row[F_PSEUDOCOST_SCORE] = down_gain * up_gain;
            row[F_INFERENCES_DOWN] = history->inferences_down;
            row[F_INFERENCES_UP] = history->inferences_up;
            row[F_CUTOFFS_DOWN] = history->cutoffs_down;
            row[F_CUTOFFS_UP] = history->cutoffs_up;

            if( row[F_PSEUDOCOST_SCORE] > max_pseudocost_score )
                max_pseudocost_score = row[F_PSEUDOCOST_SCORE];

            if( history->conflict_score > max_conflict_score )
                max_conflict_score = history->conflict_score;
        }

        row[F_OBJECTIVE_GAP] =
            (node->objective_gap > 0.0) ? node->objective_gap : 0.0;
        row[F_HAS_INCUMBENT] = (node->objective_gap >= 0.0) ? 1.0 : 0.0;

        row[F_LP_VALUE] = value;
        row[F_FRACTIONALITY] = (value < 0.5) ? value : 1.0 - value;
        row[F_DEGREE] = (double)(last - first);
        row[F_FREE_DEGREE] = (double)free_degree;
        row[F_FRACTIONAL_DEGREE] = fractional_degrees[vertex];
        row[F_NEIGHBOUR_LP_SUM] = neighbour_lp_sum;
        row[F_NEIGHBOUR_LP_MAX] = neighbour_lp_max;
        row[F_TIGHT_EDGES] = (double)tight_edges;
        row[F_UP_MASS_CHANGE] = neighbour_lp_sum - (1.0 - value);
        row[F_NEIGHBOUR_FRACTIONAL_DEGREE_SUM] =
            neighbour_fractional_degree_sum;
        row[F_FRACTIONAL_TRIANGLES] = (double)triangles;
        row[F_LP_VALUE_TIMES_NEIGHBOUR_SUM] = value * neighbour_lp_sum;
        row[F_NODE_DEPTH] = (double)node_depth;
        row[F_CANDIDATE_FRACTION] = candidate_fraction;
        row[F_FIXED_FRACTION] = fixed_fraction;

        if( value > max_lp_value )
            max_lp_value = value;

        if( neighbour_lp_sum > max_neighbour_lp_sum )
            max_neighbour_lp_sum = neighbour_lp_sum;

        if( fractional_degrees[vertex] > max_fractional_degree )
            max_fractional_degree = fractional_degrees[vertex];
    }

    /* Features relative to the other candidates of the node. */
    for( c = 0; c < number_of_candidates; ++c )
    {
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;

        row[F_LP_VALUE_RELATIVE] = row[F_LP_VALUE] / max_lp_value;

        row[F_NEIGHBOUR_LP_SUM_RELATIVE] =
            (max_neighbour_lp_sum > 0.0)
            ? row[F_NEIGHBOUR_LP_SUM] / max_neighbour_lp_sum : 0.0;

        row[F_FRACTIONAL_DEGREE_RELATIVE] =
            (max_fractional_degree > 0.0)
            ? row[F_FRACTIONAL_DEGREE] / max_fractional_degree : 0.0;

        row[F_PSEUDOCOST_SCORE_RELATIVE] =
            row[F_PSEUDOCOST_SCORE] / max_pseudocost_score;

        row[F_CONFLICT_SCORE_RELATIVE] =
            (max_conflict_score > 0.0)
            ? candidate_histories[c].conflict_score / max_conflict_score
            : 0.0;
    }

    /* Ranks: share of the candidates of the node with a smaller value. */
    for( c = 0; c < number_of_candidates; ++c )
    {
        double* row = features + (size_t)c * MIS_BRANCHING_FEATURE_COUNT;
        int smaller_lp_value = 0;
        int smaller_neighbour_lp_sum = 0;
        int smaller_up_mass_change = 0;
        int smaller_pseudocost_score = 0;
        int other;

        for( other = 0; other < number_of_candidates; ++other )
        {
            const double* other_row =
                features + (size_t)other * MIS_BRANCHING_FEATURE_COUNT;

            if( other_row[F_LP_VALUE] < row[F_LP_VALUE] )
                ++smaller_lp_value;

            if( other_row[F_NEIGHBOUR_LP_SUM] < row[F_NEIGHBOUR_LP_SUM] )
                ++smaller_neighbour_lp_sum;

            if( other_row[F_UP_MASS_CHANGE] < row[F_UP_MASS_CHANGE] )
                ++smaller_up_mass_change;

            if( other_row[F_PSEUDOCOST_SCORE] < row[F_PSEUDOCOST_SCORE] )
                ++smaller_pseudocost_score;
        }

        row[F_LP_VALUE_RANK] =
            (double)smaller_lp_value / (double)number_of_candidates;
        row[F_NEIGHBOUR_LP_SUM_RANK] =
            (double)smaller_neighbour_lp_sum / (double)number_of_candidates;
        row[F_UP_MASS_CHANGE_RANK] =
            (double)smaller_up_mass_change / (double)number_of_candidates;
        row[F_PSEUDOCOST_SCORE_RANK] =
            (double)smaller_pseudocost_score / (double)number_of_candidates;
    }

    if( computeCoveringFeatures(graph, node, lp_values, features, count) != 0 )
        return 1;

    return computePackingFeatures(graph, node, lp_values, features, count);
}
