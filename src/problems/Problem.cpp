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
    }

    return "unknown";
}

bool parseProblemType(const std::string& name, ProblemType& type)
{
    for (const ProblemType candidate :
         {ProblemType::MaximumIndependentSet,
          ProblemType::MinimumDominatingSet,
          ProblemType::SetCover})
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
    return type == ProblemType::SetCover ? ".scp" : ".mis";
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

bool validateProblemInstance(
    const ProblemInstance& instance,
    std::string& errorMessage
)
{
    if (!validateMISInstance(instance.graph, errorMessage))
        return false;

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
    }

    return 0;
}

std::vector<std::vector<int>> coveringRows(const ProblemInstance& instance)
{
    switch (instance.type)
    {
    case ProblemType::MaximumIndependentSet:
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

std::vector<double> objectiveCoefficients(const ProblemInstance& instance)
{
    if (instance.type == ProblemType::SetCover)
        return instance.setCover.costs;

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
    }

    return SCIP_INVALIDDATA;
}
