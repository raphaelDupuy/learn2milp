#include "io/MISBranchingModelIO.hpp"
#include "io/SetCoverInstanceIO.hpp"
#include "learning/MISAdjacency.hpp"
#include "learning/MISBranchingFeatures.h"
#include "problems/Problem.hpp"
#include "services/MISBenchmarkService.hpp"
#include "services/MISCollectionService.hpp"
#include "services/MISFeaturizationService.hpp"
#include "services/MISInstanceLoadingService.hpp"

#include <scip/scip.h>
#include <scip/scipdefplugins.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace
{
int failures = 0;

void check(bool condition, const std::string& message)
{
    if (!condition)
    {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

bool near(double a, double b)
{
    return std::fabs(a - b) < 1e-12;
}

// Every column covers `perColumn` random rows, every row is covered.
SetCoverInstance randomSetCover(int rows, int columns, int perColumn, unsigned seed)
{
    std::mt19937 random(seed);
    std::uniform_int_distribution<int> row(0, rows - 1);
    std::uniform_int_distribution<int> cost(1, 3);

    SetCoverInstance instance;
    instance.rows.resize(rows);

    for (int j = 0; j < columns; ++j)
    {
        instance.costs.push_back(cost(random));

        for (int k = 0; k < perColumn; ++k)
            instance.rows[row(random)].push_back(j);
    }

    for (int r = 0; r < rows; ++r)
    {
        if (instance.rows[r].empty())
            instance.rows[r].push_back(r % columns);
    }

    return instance;
}

bool covers(const SetCoverInstance& instance, const std::vector<int>& columns)
{
    std::vector<bool> chosen(instance.costs.size(), false);

    for (const int j : columns)
        chosen[j] = true;

    for (const auto& row : instance.rows)
    {
        bool covered = false;

        for (const int j : row)
            covered = covered || chosen[j];

        if (!covered)
            return false;
    }

    return true;
}

double costOf(const SetCoverInstance& instance, const std::vector<int>& columns)
{
    double total = 0.0;

    for (const int j : columns)
        total += instance.costs[j];

    return total;
}

// Least cost of a cover, by enumeration of all subsets of columns.
double bruteForceCover(const SetCoverInstance& instance)
{
    const int columns = static_cast<int>(instance.costs.size());
    double best = -1.0;

    for (unsigned subset = 0; subset < (1u << columns); ++subset)
    {
        std::vector<int> chosen;

        for (int j = 0; j < columns; ++j)
        {
            if (subset & (1u << j))
                chosen.push_back(j);
        }

        if (covers(instance, chosen)
            && (best < 0.0 || costOf(instance, chosen) < best))
            best = costOf(instance, chosen);
    }

    return best;
}

double solveModel(const SetCoverInstance& instance)
{
    SCIP* scip = nullptr;

    if (SCIPcreate(&scip) != SCIP_OKAY)
        return -1.0;

    double value = -1.0;
    std::vector<SCIP_VAR*> vars;

    if (SCIPincludeDefaultPlugins(scip) == SCIP_OKAY
        && SCIPsetIntParam(scip, "display/verblevel", 0) == SCIP_OKAY
        && buildProblemModel(scip, ProblemInstance::fromSetCover(instance), vars)
            == SCIP_OKAY
        && SCIPsolve(scip) == SCIP_OKAY
        && SCIPgetStatus(scip) == SCIP_STATUS_OPTIMAL)
    {
        value = SCIPgetPrimalbound(scip);
    }

    SCIPfree(&scip);
    return value;
}

void testNames()
{
    ProblemType type = ProblemType::MaximumIndependentSet;

    check(parseProblemType("setcover", type) && type == ProblemType::SetCover,
          "setcover is parsed");
    check(std::string(problemInstanceExtension(ProblemType::SetCover)) == ".scp"
              && std::string(problemInstanceExtension(
                     ProblemType::MinimumDominatingSet)) == ".mis",
          "instance extensions");
}

void testIO(const std::filesystem::path& workDir)
{
    // Two rows, three columns; the second row lists a column twice.
    const std::string text = "2 3\n5 1 2.5\n2\n1 3\n3 2 3 3\n";
    std::istringstream input(text);
    SetCoverInstance instance;
    std::string error;

    check(readSetCoverInstance(input, instance, error)
              && instance.costs == std::vector<double>{5, 1, 2.5}
              && instance.rows.size() == 2
              && instance.rows[0] == std::vector<int>{0, 2}
              && instance.rows[1] == std::vector<int>{1, 2, 2},
          "an OR-Library file is read " + error);

    std::ostringstream written;
    SetCoverInstance again;
    std::istringstream back((writeSetCoverInstance(written, instance, error),
                             written.str()));

    check(readSetCoverInstance(back, again, error)
              && again.costs == instance.costs && again.rows == instance.rows,
          "a written instance reads back the same");

    const std::vector<std::pair<std::string, std::string>> invalid = {
        {"2", "missing header"},
        {"1 2\n1\n", "missing cost"},
        {"1 2\n1 1\n1\n3\n", "column out of range"},
        {"1 2\n1 1\n1\n0\n", "column 0"},
        {"1 2\n1 1\n0\n", "empty row"},
        {"1 2\n0 1\n1\n1\n", "zero cost"},
        {"1 2\n1 1\n1\n1\n7\n", "trailing data"},
    };

    for (const auto& [content, what] : invalid)
    {
        std::istringstream bad(content);
        SetCoverInstance ignored;
        error.clear();
        check(!readSetCoverInstance(bad, ignored, error) && !error.empty(),
              "refused: " + what);
    }

    // Loading through the service, from a file.
    const auto path = workDir / "small.scp";
    std::ofstream(path) << text;

    ProblemInstance loaded;
    check(loadProblemInstance(ProblemType::SetCover, path, loaded, error)
              && loaded.type == ProblemType::SetCover && loaded.graph.n == 3
              && loaded.graph.edges.empty()
              && numberOfConstraints(loaded) == 2
              && validateProblemInstance(loaded, error),
          "a set cover instance is loaded as a graph of three vertices " + error);
    check(listProblemInstances(ProblemType::SetCover, workDir)
              == std::vector<std::filesystem::path>{path},
          "the .scp files of a directory are listed");
}

void testAgainstEnumeration()
{
    for (unsigned seed = 1; seed <= 8; ++seed)
    {
        const SetCoverInstance instance = randomSetCover(8, 12, 2, seed);
        const double optimum = bruteForceCover(instance);
        const double solved = solveModel(instance);

        check(std::fabs(solved - optimum) < 1e-6,
              "seed " + std::to_string(seed) + ": SCIP finds the optimum ("
                  + std::to_string(solved) + " vs " + std::to_string(optimum)
                  + ")");
    }

    SetCoverInstance invalid;
    invalid.costs = {1.0};
    invalid.rows = {{1}};
    SCIP* scip = nullptr;
    SCIPcreate(&scip);
    SCIPincludeDefaultPlugins(scip);
    std::vector<SCIP_VAR*> vars;
    check(buildProblemModel(scip, ProblemInstance::fromSetCover(invalid), vars)
                  == SCIP_INVALIDDATA
              && vars.empty(),
          "a column outside the instance is refused");
    SCIPfree(&scip);
}

/*
 * Covering features on a small instance, computed by hand. Columns 0 to
 * 2 are candidates with LP values 0.7, 0.3, 0.7; column 3 is fixed to 1,
 * so rows 2 and 3 are covered. Rows 0 and 1 have activity 1 (tight), row
 * 4 has activity 1.7.
 */
void testCoveringFeatures()
{
    SetCoverInstance instance;
    instance.costs = {2, 4, 1, 3};
    instance.rows = {{0, 1}, {1, 2}, {0, 2, 3}, {3}, {0, 1, 2}};

    const MISAdjacency adjacency =
        buildProblemAdjacency(ProblemInstance::fromSetCover(instance));
    const MISFeatureGraph graph = adjacency.view();

    const MISVertexState states[] = {
        MIS_VERTEX_FRACTIONAL, MIS_VERTEX_FRACTIONAL, MIS_VERTEX_FRACTIONAL,
        MIS_VERTEX_FIXED_ONE};
    const int candidates[] = {0, 1, 2};
    const double values[] = {0.7, 0.3, 0.7};
    const MISCandidateHistory histories[3] = {};

    MISBranchingNode node{};
    node.vertex_states = states;
    node.number_of_candidates = 3;
    node.candidate_vertices = candidates;
    node.candidate_lp_values = values;
    node.candidate_histories = histories;
    node.objective_gap = -1.0;

    std::vector<double> work(MISbranchingFeatureWorkSize(4));
    std::vector<double> features(3 * MIS_BRANCHING_FEATURE_COUNT);

    check(graph.number_of_rows == 5
              && MIScomputeBranchingFeatures(
                     &graph, &node, work.data(), features.data()) == 0,
          "covering features are computed");

    const double a = 0.7 / 1.7;
    const double b = 0.3 / 1.7;
    const std::vector<std::vector<double>> expected = {
        // objective, relative, rank, rows, open, tight, free min, free mean,
        // share max, share mean, fractional mean, deficit, deficit rank,
        // greedy ratio rank
        {0.5, 0.5, 1.0 / 3, 3, 2, 1, 2, 2.5, 0.7, (0.7 + a) / 2, 2.5, 0.7,
         1.0 / 3, 1.0 / 3},
        {1.0, 1.0, 2.0 / 3, 3, 3, 2, 2, 7.0 / 3, 0.3, (0.6 + b) / 3, 7.0 / 3,
         0.6, 0.0, 2.0 / 3},
        {0.25, 0.25, 0.0, 3, 2, 1, 2, 2.5, 0.7, (0.7 + a) / 2, 2.5, 0.7,
         1.0 / 3, 0.0},
    };

    for (int c = 0; c < 3; ++c)
    {
        for (int k = 0; k < 14; ++k)
        {
            const int f = MIS_BRANCHING_GRAPH_FEATURE_COUNT + k;
            const double value = features[c * MIS_BRANCHING_FEATURE_COUNT + f];

            check(near(value, expected[c][k]),
                  "candidate " + std::to_string(c) + ", "
                      + MISbranchingFeatureName(f) + ": "
                      + std::to_string(value) + " instead of "
                      + std::to_string(expected[c][k]));
        }
    }

    /*
     * Estimates of the two children (version 5). Largest cost C = 4; rows
     * 0, 1 and 4 are open with activities 1, 1 and 1.7; the cheapest
     * vertex that can grow is 0 then 1 in row 0, 2 then 1 in row 1, 2
     * then 0 in row 4. Candidate 0 at 0 loses 0.7 of row 0, bought back
     * from vertex 1 (cost 4); at 1 it makes nothing useless. Candidate 1
     * at 1 makes 0 and 2 useless (2 * 0.7 + 1 * 0.7 = 2.1 freed).
     * Candidate 2 at 0 loses 0.7 of row 1, bought back from vertex 1. The
     * LP objective is 2 * 0.7 + 4 * 0.3 + 1 * 0.7 + 3 = 6.3.
     */
    const std::vector<std::vector<double>> estimates = {
        // replacement, down net, dearest row, freed, up net, score,
        // score rank, LP cost share, dominated
        {0.7, 0.35, 2.0, 0.0, 0.15, 0.35 * 0.15, 2.0 / 3, 1.4 / 6.3, 0},
        {0.225, -0.075, 0.5, 0.525, 0.175, 1e-6 * 0.175, 0.0, 1.2 / 6.3, 0},
        {0.7, 0.525, 4.0, 0.0, 0.075, 0.525 * 0.075, 1.0 / 3, 0.7 / 6.3, 0},
    };

    for (int c = 0; c < 3; ++c)
    {
        for (int k = 0; k < 9; ++k)
        {
            const int f = MIS_BRANCHING_GRAPH_FEATURE_COUNT + 14 + k;
            const double value = features[c * MIS_BRANCHING_FEATURE_COUNT + f];

            check(near(value, estimates[c][k]),
                  "candidate " + std::to_string(c) + ", "
                      + MISbranchingFeatureName(f) + ": "
                      + std::to_string(value) + " instead of "
                      + std::to_string(estimates[c][k]));
        }
    }

    // Prefixes: the features below the prefix are those of the full
    // computation, bit for bit; the blocks beyond it are left at 0.
    for (const int count : {MIS_BRANCHING_GRAPH_FEATURE_COUNT, MIS_BRANCHING_GRAPH_FEATURE_COUNT + 14})
    {
        std::vector<double> prefix(3 * MIS_BRANCHING_FEATURE_COUNT, -7.0);
        bool same = MIScomputeBranchingFeaturePrefix(&graph, &node, work.data(), prefix.data(), count) == 0;

        for (int c = 0; c < 3; ++c)
        {
            for (int f = 0; f < MIS_BRANCHING_FEATURE_COUNT; ++f)
            {
                const double full = features[c * MIS_BRANCHING_FEATURE_COUNT + f];
                const double part = prefix[c * MIS_BRANCHING_FEATURE_COUNT + f];
                same = same && (f < count ? part == full : part == 0.0);
            }
        }

        check(same, "prefix of " + std::to_string(count) + " features");
    }

    // Two identical columns: the one of larger index is dominated.
    {
        SetCoverInstance twins;
        twins.costs = {5, 5};
        twins.rows = {{0, 1}, {0, 1}};

        const MISAdjacency twinAdjacency =
            buildProblemAdjacency(ProblemInstance::fromSetCover(twins));
        const MISFeatureGraph twinGraph = twinAdjacency.view();
        const MISVertexState twinStates[] = {MIS_VERTEX_FRACTIONAL, MIS_VERTEX_FRACTIONAL};
        const int twinCandidates[] = {0, 1};
        const double twinValues[] = {0.5, 0.5};
        const MISCandidateHistory twinHistories[2] = {};

        MISBranchingNode twinNode{};
        twinNode.vertex_states = twinStates;
        twinNode.number_of_candidates = 2;
        twinNode.candidate_vertices = twinCandidates;
        twinNode.candidate_lp_values = twinValues;
        twinNode.candidate_histories = twinHistories;
        twinNode.objective_gap = -1.0;

        std::vector<double> twinWork(MISbranchingFeatureWorkSize(2));
        std::vector<double> twinFeatures(2 * MIS_BRANCHING_FEATURE_COUNT);
        const int dominated = MIS_BRANCHING_GRAPH_FEATURE_COUNT + 22;

        check(MIScomputeBranchingFeatures(&twinGraph, &twinNode, twinWork.data(),
                                          twinFeatures.data()) == 0
                  && twinFeatures[dominated] == 0.0
                  && twinFeatures[MIS_BRANCHING_FEATURE_COUNT + dominated] == 1.0
                  // Each twin at 1 makes the other useless.
                  && near(twinFeatures[MIS_BRANCHING_GRAPH_FEATURE_COUNT + 17], 0.5),
              "of two identical columns, the second is dominated");
    }

    // The graph features see a graph without edges.
    check(features[2] == 0.0 && features[MIS_BRANCHING_FEATURE_COUNT + 2] == 0.0,
          "a set cover column has no neighbour");

    // Inconsistent rows are refused.
    MISFeatureGraph broken = graph;
    const int badRows[] = {0, 9};
    broken.vertex_rows = badRows;
    const int badOffsets[] = {0, 1, 2, 2, 2};
    broken.vertex_row_offsets = badOffsets;
    check(MIScomputeBranchingFeatures(
              &broken, &node, work.data(), features.data()) != 0,
          "a row outside the instance is refused");
}

// Linear model reading one feature, as written by the training script.
void writeModel(const std::filesystem::path& path, const std::string& feature,
                double weight)
{
    std::ofstream file(path);
    file << "MIS_BRANCHING_MODEL 1\nfeatures 1\nfeature " << feature
         << " 0 1\nlayers 1\nlayer 1 1 linear\n" << weight << "\n0\n";
}

void testChain(const std::filesystem::path& workDir)
{
    const SetCoverInstance setCover = randomSetCover(100, 200, 8, 4);
    const ProblemInstance instance = ProblemInstance::fromSetCover(setCover);

    const auto solve = [&](const std::string& rule, MISBenchmarkResult& result,
                           const std::vector<int>& start = {},
                           const std::filesystem::path& model = {})
    {
        MISBenchmarkConfig config;
        config.branchingRule = rule;
        config.startSolution = start;
        config.learnedModelPath = model;

        std::string error;
        const bool ok = benchmarkProblem(instance, config, result, error);

        if (!ok)
            std::cerr << "  " << rule << ": " << error << '\n';

        return ok && result.solved;
    };

    MISBenchmarkResult reference;
    check(solve("relpscost", reference) && reference.exploredNodes > 1,
          "relpscost solves the set cover by branching ("
              + std::to_string(reference.exploredNodes) + " nodes)");
    check(covers(setCover, reference.selectedVertices)
              && std::fabs(costOf(setCover, reference.selectedVertices)
                           - reference.primalBound) < 1e-6,
          "its solution is a cover of the cost it reports");

    for (const std::string rule : {"misfullstrong", "misfullstrong_nocutoff"})
    {
        MISBenchmarkResult result;
        check(solve(rule, result)
                  && std::fabs(result.primalBound - reference.primalBound) < 1e-6,
              rule + " proves the same optimum");
    }

    MISBenchmarkResult started;
    check(solve("relpscost", started, reference.selectedVertices)
              && std::fabs(started.primalBound - reference.primalBound) < 1e-6,
          "the optimum given first is accepted");

    const auto modelPath = workDir / "deficit.model";
    writeModel(modelPath, "down_deficit", 1.0);

    {
        LoadedMISBranchingModel deficit;
        std::string modelError;
        check(loadMISBranchingModel(modelPath, deficit, modelError)
                  && MISbranchingModelFeaturePrefix(&deficit.view())
                         == MIS_BRANCHING_GRAPH_FEATURE_COUNT + 12,
              "a model reading down_deficit needs the first 56 features " + modelError);
    }

    MISBenchmarkResult learned;
    check(solve("mislearned", learned, {}, modelPath)
              && std::fabs(learned.primalBound - reference.primalBound) < 1e-6,
          "the learned rule reading a covering feature proves the same optimum");

    // Collection, then featurization: the covering features are written.
    MISCollectionConfig config;
    config.instanceName = "cover.scp";
    config.nodeLimit = 30;

    MISCollectionResult collected;
    std::string error;
    const bool ok = collectStrongBranchingSamples(
        instance, config, workDir / "cover", collected, error);

    std::ifstream metadata(collected.metadataPath);
    std::string line;
    bool named = false;
    bool rows = false;

    while (std::getline(metadata, line))
    {
        named = named || line == "problem \"setcover\"";
        rows = rows
            || line == "number_of_rows " + std::to_string(setCover.rows.size());
    }

    check(ok && collected.numberOfSamples > 0 && named && rows,
          "samples are collected on the set cover, and the metadata name "
          "the problem and its rows " + error);

    MISFeaturizationResult featurized;
    const auto table = workDir / "cover.sb.features.csv";
    check(featurizeStrongBranchingSamples(
              instance, collected.nodesPath, collected.candidatesPath, table,
              featurized, error)
              && featurized.numberOfSamples == collected.numberOfSamples,
          "the samples are featurized " + error);

    std::ifstream tableFile(table);
    std::string header;
    std::getline(tableFile, header);
    check(header == misFeatureTableHeader(true)
              && header.find(",cost_per_open_row_rank") != std::string::npos,
          "the feature table has the covering features");

    // The MIS keeps its 44 features.
    check(misFeatureTableHeader().find(",objective,") == std::string::npos,
          "the MIS table has no covering feature");
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " WORK_DIR\n";
        return 2;
    }

    const std::filesystem::path workDir(argv[1]);
    std::filesystem::remove_all(workDir);
    std::filesystem::create_directories(workDir);

    testNames();
    testIO(workDir);
    testAgainstEnumeration();
    testCoveringFeatures();
    testChain(workDir);

    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }

    std::cout << "All set cover tests passed\n";
    return 0;
}
