#include "learning/MISAdjacency.hpp"
#include "learning/MISBranchingFeatures.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace
{

int failures = 0;

void check(bool condition, const std::string& testName)
{
    if (condition)
    {
        std::cout << "[PASS] " << testName << '\n';
    }
    else
    {
        std::cerr << "[FAIL] " << testName << '\n';
        ++failures;
    }
}

/*
 * Reference node, with values computed by hand.
 *
 *   0 - 1        vertices 0, 1, 2: fractional (0.5, 0.25, 0.5)
 *   | \ |        vertex 3: free, LP value 0
 *   5   2 - 3    vertex 4: fixed to 1
 *   |       |    vertex 5: fixed to 0
 *   + - 4 - +
 */
struct Reference
{
    MISInstance instance{
        6,
        {{0, 1}, {0, 2}, {0, 5}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}
    };

    MISAdjacency adjacency = buildMISAdjacency(instance);

    std::vector<MISVertexState> states{
        MIS_VERTEX_FRACTIONAL,
        MIS_VERTEX_FRACTIONAL,
        MIS_VERTEX_FRACTIONAL,
        MIS_VERTEX_FREE_LP_ZERO,
        MIS_VERTEX_FIXED_ONE,
        MIS_VERTEX_FIXED_ZERO
    };

    // Candidates deliberately not in vertex order.
    std::vector<int> vertices{2, 0, 1};
    std::vector<double> values{0.5, 0.5, 0.25};
    int depth = 3;

    // Pseudo-costs down and up, their counts, inferences, cutoffs and
    // conflict score of each candidate.
    std::vector<MISCandidateHistory> histories{
        {2.0, 4.0, 1.0, 3.0, 0.5, 1.5, 0.0, 0.25, 2.0},
        {1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 8.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 4.0}
    };
    double gap = 1.5;

    std::vector<double> work = std::vector<double>(
        MISbranchingFeatureWorkSize(6), -7.0);
    std::vector<double> features = std::vector<double>(
        3 * MIS_BRANCHING_FEATURE_COUNT, -7.0);

    int compute()
    {
        const MISFeatureGraph graph = adjacency.view();

        MISBranchingNode node;
        node.vertex_states = states.data();
        node.node_depth = depth;
        node.number_of_candidates = static_cast<int>(vertices.size());
        node.candidate_vertices = vertices.data();
        node.candidate_lp_values = values.data();
        node.candidate_histories = histories.data();
        node.objective_gap = gap;

        return MIScomputeBranchingFeatures(
            &graph, &node, work.data(), features.data());
    }
};

bool rowEquals(
    const std::vector<double>& features,
    int row,
    const std::vector<double>& expected
)
{
    // Without covering rows, the covering features are 0.
    bool equal = expected.size() == MIS_BRANCHING_GRAPH_FEATURE_COUNT;

    for (int f = 0; equal && f < MIS_BRANCHING_FEATURE_COUNT; ++f)
    {
        const double value =
            features[row * MIS_BRANCHING_FEATURE_COUNT + f];
        const double wanted =
            f < MIS_BRANCHING_GRAPH_FEATURE_COUNT ? expected[f] : 0.0;

        if (std::fabs(value - wanted) > 1e-12)
        {
            std::cerr << "  row " << row << ", "
                      << MISbranchingFeatureName(f) << ": got " << value
                      << ", expected " << wanted << '\n';
            equal = false;
        }
    }

    return equal;
}

void testAdjacency()
{
    const Reference reference;
    const auto& adjacency = reference.adjacency;

    check(
        adjacency.offsets == std::vector<int>({0, 3, 5, 8, 10, 12, 14})
        && adjacency.neighbours == std::vector<int>(
            {1, 2, 5, 0, 2, 0, 1, 3, 2, 4, 3, 5, 0, 4}),
        "Adjacency lists are complete and sorted"
    );

    const MISAdjacency empty = buildMISAdjacency(MISInstance{0, {}});

    check(
        empty.offsets == std::vector<int>({0}) && empty.neighbours.empty(),
        "Empty graph has an empty adjacency"
    );
}

void testReferenceValues()
{
    Reference reference;

    check(reference.compute() == 0, "Reference node is accepted");

    // Columns: lp_value, fractionality, degree, free_degree,
    // fractional_degree, neighbour_lp_sum, neighbour_lp_max, tight_edges,
    // up_mass_change, neighbour_fractional_degree_sum,
    // fractional_triangles, lp_value_times_neighbour_sum,
    // lp_value_relative, neighbour_lp_sum_relative,
    // fractional_degree_relative, node_depth, candidate_fraction,
    // fixed_fraction; then two_hop_lp_sum, neighbour_lp_min, down_room,
    // blocked_neighbours, clique_weight, clique_size, tight_cliques,
    // clique_weight_mean, clique_weight_min, lp_value_rank,
    // neighbour_lp_sum_rank, up_mass_change_rank; then pseudocost_down,
    // pseudocost_up, pseudocost_count_down, pseudocost_count_up,
    // pseudocost_score, pseudocost_score_relative, pseudocost_score_rank,
    // inferences_down, inferences_up, cutoffs_down, cutoffs_up,
    // conflict_score_relative, objective_gap, has_incumbent.
    //
    // Vertices 0, 1 and 2 form a triangle of LP weight 1.25: every
    // candidate finds it from each of its two fractional neighbours.
    const double third = 1.0 / 3.0;

    check(
        rowEquals(reference.features, 0, {
            0.5, 0.5, 3, 3, 2, 0.75, 0.5, 1, 0.25, 4, 1, 0.375,
            1.0, 0.75, 1.0, 3, 0.5, third,
            3.25, 0.25, 0.5, 1, 1.25, 3, 2, 1.25, 1.25, third, 0, 0,
            2, 4, 1, 3, 2, 1, 2 * third, 0.5, 1.5, 0, 0.25, 0.5, 1.5, 1}),
        "Vertex 2: free neighbour at 0 counts as free, not fractional"
    );

    check(
        rowEquals(reference.features, 1, {
            0.5, 0.5, 3, 2, 2, 0.75, 0.5, 1, 0.25, 4, 1, 0.375,
            1.0, 0.75, 1.0, 3, 0.5, third,
            3.25, 0.25, 0.5, 1, 1.25, 3, 2, 1.25, 1.25, third, 0, 0,
            1, 1, 0, 0, 0.25, 0.125, third, 0, 0, 0, 0, 0, 1.5, 1}),
        "Vertex 0: fixed neighbour is neither free nor fractional"
    );

    check(
        rowEquals(reference.features, 2, {
            0.25, 0.25, 2, 2, 2, 1.0, 0.5, 0, 0.25, 4, 1, 0.25,
            0.5, 1.0, 1.0, 3, 0.5, third,
            1.5, 0.5, 0, 0, 1.25, 3, 2, 1.25, 1.25, 0, 2 * third, 0,
            0, 8, 2, 1, 6e-6, 3e-6, 0, 0, 0, 1, 0, 1, 1.5, 1}),
        "Vertex 1: no tight edge, largest neighbour sum, no room, "
        "zero pseudo-cost replaced by the smallest gain"
    );

    // Without incumbent, the gap is reported as 0 and flagged.
    Reference open;
    open.gap = MISbranchingObjectiveGap(-10.0, 1e20, 0);

    check(
        open.gap == -1.0
        && MISbranchingObjectiveGap(-10.0, -8.5, 1) == 1.5
        && MISbranchingObjectiveGap(-10.0, -10.5, 1) == 0.0
        && open.compute() == 0
        && open.features[MIS_BRANCHING_GRAPH_FEATURE_COUNT - 2] == 0.0
        && open.features[MIS_BRANCHING_GRAPH_FEATURE_COUNT - 1] == 0.0,
        "Node without incumbent has no gap"
    );
}

void testOrderIndependence()
{
    // Reordering the candidates only reorders the rows.
    Reference first;
    Reference second;

    second.vertices = {0, 1, 2};
    second.values = {0.5, 0.25, 0.5};
    second.histories = {
        first.histories[1], first.histories[2], first.histories[0]};

    const bool computed = first.compute() == 0 && second.compute() == 0;

    const auto row = [](const Reference& reference, int index)
    {
        return std::vector<double>(
            reference.features.begin()
                + index * MIS_BRANCHING_FEATURE_COUNT,
            reference.features.begin()
                + (index + 1) * MIS_BRANCHING_FEATURE_COUNT);
    };

    check(
        computed
        && row(first, 0) == row(second, 2)
        && row(first, 1) == row(second, 0)
        && row(first, 2) == row(second, 1),
        "Candidate order only changes the row order"
    );
}

void testNames()
{
    std::set<std::string> names;
    bool valid = true;

    for (int f = 0; f < MIS_BRANCHING_FEATURE_COUNT; ++f)
    {
        const char* name = MISbranchingFeatureName(f);

        valid = valid && name != nullptr && std::string(name) != "";

        if (name != nullptr)
            names.insert(name);
    }

    check(
        valid
        && names.size() == MIS_BRANCHING_FEATURE_COUNT
        && MISbranchingFeatureName(-1) == nullptr
        && MISbranchingFeatureName(MIS_BRANCHING_FEATURE_COUNT) == nullptr
        && std::string(MISbranchingFeatureName(0)) == "lp_value",
        "Feature names are distinct and bounded"
    );
}

template <typename Mutation>
void testRejection(const std::string& testName, Mutation mutate)
{
    Reference reference;
    mutate(reference);

    check(reference.compute() != 0, testName);
}

void testRejections()
{
    testRejection(
        "Fractional vertex without candidate is rejected",
        [](Reference& r) { r.states[3] = MIS_VERTEX_FRACTIONAL; }
    );

    testRejection(
        "Candidate that is not fractional is rejected",
        [](Reference& r) { r.vertices[0] = 3; }
    );

    testRejection(
        "Duplicate candidate is rejected",
        [](Reference& r) { r.vertices[1] = 2; }
    );

    testRejection(
        "Candidate outside the vertex range is rejected",
        [](Reference& r) { r.vertices[2] = 6; }
    );

    testRejection(
        "Integral candidate LP value is rejected",
        [](Reference& r) { r.values[0] = 1.0; }
    );

    testRejection(
        "NaN candidate LP value is rejected",
        [](Reference& r) { r.values[0] = std::nan(""); }
    );

    testRejection(
        "Unknown vertex state is rejected",
        [](Reference& r) { r.states[5] = MIS_VERTEX_UNKNOWN; }
    );

    Reference reference;
    const MISFeatureGraph graph = reference.adjacency.view();

    MISBranchingNode complete;
    complete.vertex_states = reference.states.data();
    complete.node_depth = 0;
    complete.number_of_candidates = 3;
    complete.candidate_vertices = reference.vertices.data();
    complete.candidate_lp_values = reference.values.data();
    complete.candidate_histories = reference.histories.data();
    complete.objective_gap = -1.0;

    MISBranchingNode withoutStates = complete;
    withoutStates.vertex_states = nullptr;

    MISBranchingNode withoutHistories = complete;
    withoutHistories.candidate_histories = nullptr;

    check(
        MIScomputeBranchingFeatures(
            nullptr, &complete, reference.work.data(),
            reference.features.data()) != 0
        && MIScomputeBranchingFeatures(
            &graph, nullptr, reference.work.data(),
            reference.features.data()) != 0
        && MIScomputeBranchingFeatures(
            &graph, &withoutStates, reference.work.data(),
            reference.features.data()) != 0
        && MIScomputeBranchingFeatures(
            &graph, &withoutHistories, reference.work.data(),
            reference.features.data()) != 0
        && MIScomputeBranchingFeatures(
            &graph, &complete, reference.work.data(),
            reference.features.data()) == 0,
        "Missing arrays are rejected"
    );
}

void testNoCandidate()
{
    // A node without fractional vertex has no row to compute.
    Reference reference;

    reference.states = {
        MIS_VERTEX_FIXED_ONE, MIS_VERTEX_FIXED_ZERO, MIS_VERTEX_FIXED_ZERO,
        MIS_VERTEX_FREE_LP_ONE, MIS_VERTEX_FIXED_ZERO, MIS_VERTEX_FIXED_ZERO
    };
    reference.vertices.clear();
    reference.values.clear();

    check(
        reference.compute() == 0 && reference.features[0] == -7.0,
        "Node without candidate is accepted and writes nothing"
    );

    const MISAdjacency empty = buildMISAdjacency(MISInstance{0, {}});
    const MISFeatureGraph graph = empty.view();

    MISBranchingNode nothing{};

    check(
        MIScomputeBranchingFeatures(&graph, &nothing, nullptr, nullptr) == 0
        && MISbranchingFeatureWorkSize(0) == 0,
        "Empty graph is accepted"
    );
}

} // namespace

void testAdjacencyMatrix()
{
    // A dense random graph, with many triangles and cliques among the
    // fractional vertices: the features are the same, to the bit, with
    // the bit matrix and with the sorted lists.
    std::mt19937 generator(7);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    MISInstance instance{60, {}};

    for (int u = 0; u < instance.n; ++u)
        for (int v = u + 1; v < instance.n; ++v)
            if (uniform(generator) < 0.3)
                instance.edges.push_back({u, v});

    const MISAdjacency adjacency = buildMISAdjacency(instance);
    const MISFeatureGraph withMatrix = adjacency.view();
    MISFeatureGraph withoutMatrix = withMatrix;
    withoutMatrix.adjacency_matrix = nullptr;

    bool matrixMatches = withMatrix.adjacency_matrix != nullptr;
    const int row = MIS_ADJACENCY_MATRIX_ROW_BYTES(instance.n);

    for (int u = 0; matrixMatches && u < instance.n; ++u)
    {
        std::set<int> neighbours(
            adjacency.neighbours.begin() + adjacency.offsets[u],
            adjacency.neighbours.begin() + adjacency.offsets[u + 1]);

        for (int w = 0; w < instance.n; ++w)
        {
            const bool bit =
                (withMatrix.adjacency_matrix[u * row + w / 8] >> (w % 8)) & 1;
            matrixMatches = matrixMatches && bit == (neighbours.count(w) > 0);
        }
    }

    check(matrixMatches, "Adjacency bit matrix holds exactly the edges");

    std::vector<MISVertexState> states(instance.n);
    std::vector<int> vertices;
    std::vector<double> values;

    for (int v = 0; v < instance.n; ++v)
    {
        const double draw = uniform(generator);

        if (draw < 0.6)
        {
            states[v] = MIS_VERTEX_FRACTIONAL;
            vertices.push_back(v);
            values.push_back(0.05 + 0.9 * uniform(generator));
        }
        else
        {
            states[v] = (draw < 0.8) ? MIS_VERTEX_FREE_LP_ZERO : MIS_VERTEX_FIXED_ZERO;
        }
    }

    const std::vector<MISCandidateHistory> histories(vertices.size());

    MISBranchingNode node;
    node.vertex_states = states.data();
    node.node_depth = 4;
    node.number_of_candidates = static_cast<int>(vertices.size());
    node.candidate_vertices = vertices.data();
    node.candidate_lp_values = values.data();
    node.candidate_histories = histories.data();
    node.objective_gap = 2.0;

    std::vector<double> work(MISbranchingFeatureWorkSize(instance.n));
    std::vector<double> fast(vertices.size() * MIS_BRANCHING_FEATURE_COUNT);
    std::vector<double> slow(fast.size());

    check(
        MIScomputeBranchingFeatures(&withMatrix, &node, work.data(), fast.data()) == 0
        && MIScomputeBranchingFeatures(&withoutMatrix, &node, work.data(), slow.data()) == 0
        && std::memcmp(fast.data(), slow.data(), fast.size() * sizeof(double)) == 0,
        "Features are the same with and without the bit matrix ("
            + std::to_string(vertices.size()) + " candidates)"
    );
}

int main()
{
    testAdjacency();
    testReferenceValues();
    testOrderIndependence();
    testNames();
    testRejections();
    testNoCandidate();
    testAdjacencyMatrix();

    if (failures > 0)
    {
        std::cerr << failures << " test(s) failed.\n";
        return 1;
    }

    std::cout << "All MIS branching feature tests passed.\n";
    return 0;
}
