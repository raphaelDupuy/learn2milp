#include "io/CombinatorialAuctionInstanceIO.hpp"
#include "io/MISBranchingModelIO.hpp"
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
#include <set>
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

// Every bid asks for 1 to maxBundle random items and offers the sum of
// their values plus a random bonus; every item is asked for.
CombinatorialAuctionInstance randomAuction(int items, int bids, int maxBundle,
                                           unsigned seed)
{
    std::mt19937 random(seed);
    std::uniform_int_distribution<int> item(0, items - 1);
    std::uniform_int_distribution<int> size(1, maxBundle);
    std::uniform_real_distribution<double> value(1.0, 10.0);

    std::vector<double> values(items);

    for (auto& v : values)
        v = value(random);

    CombinatorialAuctionInstance instance;
    instance.items.resize(items);

    for (int j = 0; j < bids; ++j)
    {
        std::set<int> bundle;
        const int wanted = size(random);

        while (static_cast<int>(bundle.size()) < wanted)
            bundle.insert(item(random));

        double price = value(random) * 0.3;

        for (const int i : bundle)
        {
            price += values[i];
            instance.items[i].push_back(j);
        }

        instance.prices.push_back(price);
    }

    for (int i = 0; i < items; ++i)
    {
        if (instance.items[i].empty())
            instance.items[i].push_back(i % bids);
    }

    return instance;
}

// Whether no item is sold twice.
bool isPacking(const CombinatorialAuctionInstance& instance,
               const std::vector<int>& bids)
{
    std::vector<bool> chosen(instance.prices.size(), false);

    for (const int j : bids)
        chosen[j] = true;

    for (const auto& item : canonicalAuctionItems(instance))
    {
        int sold = 0;

        for (const int j : item)
            sold += chosen[j] ? 1 : 0;

        if (sold > 1)
            return false;
    }

    return true;
}

double priceOf(const CombinatorialAuctionInstance& instance,
               const std::vector<int>& bids)
{
    double total = 0.0;

    for (const int j : bids)
        total += instance.prices[j];

    return total;
}

// Largest price of a packing, by enumeration of all subsets of bids.
double bruteForceAuction(const CombinatorialAuctionInstance& instance)
{
    const int bids = static_cast<int>(instance.prices.size());
    double best = 0.0;

    for (int mask = 0; mask < (1 << bids); ++mask)
    {
        std::vector<int> chosen;

        for (int j = 0; j < bids; ++j)
        {
            if (mask & (1 << j))
                chosen.push_back(j);
        }

        if (isPacking(instance, chosen) && priceOf(instance, chosen) > best)
            best = priceOf(instance, chosen);
    }

    return best;
}

double solveModel(const CombinatorialAuctionInstance& instance)
{
    SCIP* scip = nullptr;

    if (SCIPcreate(&scip) != SCIP_OKAY)
        return -1.0;

    double value = -1.0;
    std::vector<SCIP_VAR*> vars;

    if (SCIPincludeDefaultPlugins(scip) == SCIP_OKAY
        && SCIPsetIntParam(scip, "display/verblevel", 0) == SCIP_OKAY
        && buildProblemModel(scip, ProblemInstance::fromAuction(instance), vars)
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

    check(parseProblemType("cauctions", type)
              && type == ProblemType::CombinatorialAuction,
          "cauctions is parsed");
    check(std::string(problemTypeName(ProblemType::CombinatorialAuction)) == "cauctions"
              && std::string(problemInstanceExtension(
                     ProblemType::CombinatorialAuction)) == ".cauc",
          "name and instance extension");
}

void testIO(const std::filesystem::path& workDir)
{
    // Three items, four bids; the third item lists a bid twice.
    const std::string text = "3 4\n4 2 3 1\n2\n1 2\n2 2 3\n4 1 3 4 4\n";
    std::istringstream input(text);
    CombinatorialAuctionInstance instance;
    std::string error;

    check(readCombinatorialAuctionInstance(input, instance, error)
              && instance.prices == std::vector<double>{4, 2, 3, 1}
              && instance.items.size() == 3
              && instance.items[0] == std::vector<int>{0, 1}
              && instance.items[2] == std::vector<int>{0, 2, 3, 3},
          "a .cauc file is read " + error);

    std::ostringstream written;
    const bool wrote = writeCombinatorialAuctionInstance(written, instance, error);
    std::istringstream reread(written.str());
    CombinatorialAuctionInstance again;
    check(wrote && readCombinatorialAuctionInstance(reread, again, error)
              && again.prices == instance.prices && again.items == instance.items,
          "an instance written and read back is the same " + error);

    for (const auto& [bad, what] : std::vector<std::pair<std::string, std::string>>{
             {"1 2\n4 0\n1\n1\n", "a price of 0"},
             {"1 2\n4 1\n0\n", "an item without bid"},
             {"1 2\n4 1\n1\n3\n", "a bid outside the instance"}})
    {
        std::istringstream stream(bad);
        CombinatorialAuctionInstance ignored;
        error.clear();
        check(!readCombinatorialAuctionInstance(stream, ignored, error) && !error.empty(),
              "refused: " + what);
    }

    // The conflict graph: bids sharing an item are adjacent.
    const ProblemInstance problem = ProblemInstance::fromAuction(instance);
    const std::vector<std::pair<int, int>> edges = {
        {0, 1}, {0, 2}, {0, 3}, {1, 2}, {2, 3}};
    check(problem.graph.n == 4 && problem.graph.edges == edges
              && validateProblemInstance(problem, error),
          "the graph is the conflict graph " + error);

    ProblemInstance wrong = problem;
    wrong.graph.edges.pop_back();
    check(!validateProblemInstance(wrong, error),
          "a graph other than the conflict graph is refused");
    check(coveringRows(problem).empty() && packingRows(problem).size() == 3
              && packingRows(problem)[2] == std::vector<int>{0, 2, 3}
              && objectiveCoefficients(problem) == instance.prices,
          "the items are packing rows, the prices the objective");

    // Loading through the service, from a file.
    const auto path = workDir / "small.cauc";
    std::ofstream(path) << text;

    ProblemInstance loaded;
    check(loadProblemInstance(ProblemType::CombinatorialAuction, path, loaded, error)
              && loaded.type == ProblemType::CombinatorialAuction
              && loaded.graph.edges == edges && numberOfConstraints(loaded) == 3
              && validateProblemInstance(loaded, error),
          "an auction is loaded with its conflict graph " + error);
    check(listProblemInstances(ProblemType::CombinatorialAuction, workDir)
              == std::vector<std::filesystem::path>{path},
          "the .cauc files of a directory are listed");
}

void testAgainstEnumeration()
{
    for (unsigned seed = 1; seed <= 8; ++seed)
    {
        const CombinatorialAuctionInstance instance = randomAuction(6, 12, 3, seed);
        const double optimum = bruteForceAuction(instance);
        const double solved = solveModel(instance);

        check(std::fabs(solved - optimum) < 1e-6,
              "seed " + std::to_string(seed) + ": SCIP finds the optimum ("
                  + std::to_string(solved) + " vs " + std::to_string(optimum)
                  + ")");
    }

    CombinatorialAuctionInstance invalid;
    invalid.prices = {1.0};
    invalid.items = {{1}};
    SCIP* scip = nullptr;
    SCIPcreate(&scip);
    SCIPincludeDefaultPlugins(scip);
    std::vector<SCIP_VAR*> vars;
    check(buildProblemModel(scip, ProblemInstance::fromAuction(invalid), vars)
                  == SCIP_INVALIDDATA
              && vars.empty(),
          "a bid outside the instance is refused");
    SCIPfree(&scip);
}

/*
 * Packing features on the instance of testIO, computed by hand. Prices
 * 4, 2, 3, 1; items {0, 1}, {1, 2}, {0, 2, 3}. Bids 0 to 2 are candidates
 * with LP values 0.5, 0.5, 0.3; bid 3 is free at 0. Item activities: 1,
 * 0.8, 0.8. Largest price P = 4, LP objective 3.9.
 *
 * Bid 0 at 1 loses 2 * 0.5 + 3 * 0.3 = 1.9 from its neighbours; at 0,
 * bid 1 could grow by 0.2 (item 1), bid 2 by 0.2 (item 1), bid 3 by 0.7
 * (item 2 plus the 0.5 bid 0 leaves): best refill 0.7. Bid 1 at 0: bid 0
 * grows by 0.2 (item 2), bid 2 by 0.2 (item 2): best 0.8. Bid 2 at 0:
 * bids 0 and 1 are blocked by the saturated item 0, bid 3 grows by 0.5.
 */
void testPackingFeatures()
{
    CombinatorialAuctionInstance instance;
    instance.prices = {4, 2, 3, 1};
    instance.items = {{0, 1}, {1, 2}, {0, 2, 3}};

    const MISAdjacency adjacency =
        buildProblemAdjacency(ProblemInstance::fromAuction(instance));
    const MISFeatureGraph graph = adjacency.view();

    const MISVertexState states[] = {
        MIS_VERTEX_FRACTIONAL, MIS_VERTEX_FRACTIONAL, MIS_VERTEX_FRACTIONAL,
        MIS_VERTEX_FREE_LP_ZERO};
    const int candidates[] = {0, 1, 2};
    const double values[] = {0.5, 0.5, 0.3};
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

    check(graph.number_of_rows == 3 && graph.rows_are_packing
              && MIScomputeBranchingFeatures(
                     &graph, &node, work.data(), features.data()) == 0,
          "packing features are computed");

    const std::vector<std::vector<double>> expected = {
        // profit, relative, rank, rows, per-row rank, saturated, slack min,
        // share min, share mean, fractional mean, up lost, up net, refill,
        // down net, score, score rank, LP share
        {1.0, 1.0, 2.0 / 3, 2, 2.0 / 3, 1, 0.0, 0.5, (0.5 + 0.625) / 2, 2,
         0.475, -0.025, 0.175, 0.325, 0.325 * 1e-6, 0.0, 2.0 / 3.9},
        {0.5, 0.5, 0.0, 2, 0.0, 1, 0.0, 0.5, (0.5 + 0.625) / 2, 2,
         0.725, 0.475, 0.2, 0.05, 0.05 * 0.475, 2.0 / 3, 1.0 / 3.9},
        {0.75, 0.75, 1.0 / 3, 2, 1.0 / 3, 0, 0.2, 0.375, 0.375, 2,
         0.75, 0.225, 0.125, 0.1, 0.1 * 0.225, 1.0 / 3, 0.9 / 3.9},
    };

    for (int c = 0; c < 3; ++c)
    {
        for (int k = 0; k < 17; ++k)
        {
            const int f = MIS_BRANCHING_COVERING_FEATURE_END + k;
            const double value = features[c * MIS_BRANCHING_FEATURE_COUNT + f];

            check(std::fabs(value - expected[c][k]) < 1e-9,
                  "candidate " + std::to_string(c) + ", "
                      + MISbranchingFeatureName(f) + ": "
                      + std::to_string(value) + " instead of "
                      + std::to_string(expected[c][k]));
        }

        for (int f = MIS_BRANCHING_GRAPH_FEATURE_COUNT; f < MIS_BRANCHING_COVERING_FEATURE_END; ++f)
        {
            check(features[c * MIS_BRANCHING_FEATURE_COUNT + f] == 0.0,
                  std::string("no covering feature: ") + MISbranchingFeatureName(f));
        }
    }

    // The graph features see the conflict graph: bid 0 has 3 neighbours.
    check(features[2] == 3.0 && features[MIS_BRANCHING_FEATURE_COUNT + 2] == 2.0,
          "the graph features see the conflict graph");

    // Prefixes: the packing block is skipped below it, the features under
    // the prefix are those of the full computation.
    for (const int count : {MIS_BRANCHING_GRAPH_FEATURE_COUNT, MIS_BRANCHING_COVERING_FEATURE_END})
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
    const CombinatorialAuctionInstance auction = randomAuction(60, 150, 8, 2);
    const ProblemInstance instance = ProblemInstance::fromAuction(auction);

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
          "relpscost solves the auction by branching ("
              + std::to_string(reference.exploredNodes) + " nodes)");
    check(isPacking(auction, reference.selectedVertices)
              && std::fabs(priceOf(auction, reference.selectedVertices)
                           - reference.primalBound) < 1e-6,
          "its solution sells no item twice and has the price it reports");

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

    const auto modelPath = workDir / "loss.model";
    writeModel(modelPath, "down_net_loss", 1.0);

    {
        LoadedMISBranchingModel loss;
        std::string modelError;
        check(loadMISBranchingModel(modelPath, loss, modelError)
                  && MISbranchingModelFeaturePrefix(&loss.view())
                         == MIS_BRANCHING_COVERING_FEATURE_END + 14,
              "a model reading down_net_loss needs the first 81 features " + modelError);
    }

    MISBenchmarkResult learned;
    check(solve("mislearned", learned, {}, modelPath)
              && std::fabs(learned.primalBound - reference.primalBound) < 1e-6,
          "the learned rule reading a packing feature proves the same optimum");

    // Collection, then featurization: the packing features are written.
    MISCollectionConfig config;
    config.instanceName = "auction.cauc";
    config.nodeLimit = 30;

    MISCollectionResult collected;
    std::string error;
    const bool ok = collectStrongBranchingSamples(
        instance, config, workDir / "auction", collected, error);

    std::ifstream metadata(collected.metadataPath);
    std::string line;
    bool named = false;
    bool rows = false;

    while (std::getline(metadata, line))
    {
        named = named || line == "problem \"cauctions\"";
        rows = rows
            || line == "number_of_rows " + std::to_string(auction.items.size());
    }

    check(ok && collected.numberOfSamples > 0 && named && rows,
          "samples are collected on the auction, and the metadata name "
          "the problem and its items " + error);

    MISFeaturizationResult featurized;
    const auto table = workDir / "auction.sb.features.csv";
    const bool done = featurizeStrongBranchingSamples(
        instance, collected.nodesPath, collected.candidatesPath, table,
        featurized, error);
    check(done && featurized.numberOfSamples == collected.numberOfSamples,
          "the samples are featurized " + error);

    std::ifstream tableFile(table);
    std::string header;
    std::getline(tableFile, header);
    check(header == misFeatureTableHeader(false, true)
              && header.find(",lp_profit_share") != std::string::npos
              && header.find(",objective,") == std::string::npos,
          "the feature table has the packing features and no covering one");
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
    testPackingFeatures();
    testChain(workDir);

    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }

    std::cout << "All combinatorial auction tests passed\n";
    return 0;
}
