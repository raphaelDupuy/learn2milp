
#include "services/MISInstanceLoadingService.hpp"

#include <fstream>
#include <utility>

#include "io/InstanceMetadataIO.hpp"
#include "io/MISInstanceIO.hpp"
#include "io/CombinatorialAuctionInstanceIO.hpp"
#include "io/SetCoverInstanceIO.hpp"

bool loadMISInstance(
    const std::filesystem::path& instancePath,
    LoadedMISInstance& loadedInstance,
    std::string& errorMessage
)
{
    if (instancePath.empty())
    {
        errorMessage = "The MIS instance path is empty.";
        return false;
    }

    MISInstance parsedInstance;

    std::ifstream instanceFile(instancePath);
    if (!instanceFile.is_open())
    {
        errorMessage = "Unable to open MIS instance file: "
            + instancePath.string();
        return false;
    }

    if (!readMISInstance(instanceFile, parsedInstance, errorMessage))
    {
        errorMessage = "Invalid MIS instance file '"
            + instancePath.string() + "': " + errorMessage;
        return false;
    }

    instanceFile.close();

    const std::filesystem::path metadataPath =
        misInstanceMetadataPath(instancePath);

    InstanceMetadata parsedMetadata;

    std::ifstream metadataFile(metadataPath);
    if (!metadataFile.is_open())
    {
        errorMessage = "Unable to open metadata file: "
            + metadataPath.string();
        return false;
    }

    if (!readInstanceMetadata(
        metadataFile,
        parsedMetadata,
        errorMessage
    ))
    {
        errorMessage = "Invalid metadata file '"
            + metadataPath.string() + "': " + errorMessage;
        return false;
    }

    if (parsedMetadata.problemType != "MIS")
    {
        errorMessage = "Metadata problem type mismatch: expected 'MIS', got '"
            + parsedMetadata.problemType + "'.";
        return false;
    }

    LoadedMISInstance parsedLoadedInstance;
    parsedLoadedInstance.instance = std::move(parsedInstance);
    parsedLoadedInstance.metadata = std::move(parsedMetadata);

    loadedInstance = std::move(parsedLoadedInstance);
    errorMessage.clear();

    return true;
}

bool loadProblemInstance(
    ProblemType type,
    const std::filesystem::path& instancePath,
    ProblemInstance& instance,
    std::string& errorMessage
)
{
    if (type == ProblemType::CombinatorialAuction)
    {
        std::ifstream file(instancePath);

        if (!file.is_open())
        {
            errorMessage = "Unable to open combinatorial auction instance file: "
                + instancePath.string();
            return false;
        }

        CombinatorialAuctionInstance auction;

        if (!readCombinatorialAuctionInstance(file, auction, errorMessage))
        {
            errorMessage = "Invalid combinatorial auction instance file '"
                + instancePath.string() + "': " + errorMessage;
            return false;
        }

        instance = ProblemInstance::fromAuction(std::move(auction));
        errorMessage.clear();
        return true;
    }

    if (type != ProblemType::SetCover)
    {
        LoadedMISInstance loaded;

        if (!loadMISInstance(instancePath, loaded, errorMessage))
            return false;

        instance = ProblemInstance::fromGraph(type, std::move(loaded.instance));
        return true;
    }

    std::ifstream file(instancePath);

    if (!file.is_open())
    {
        errorMessage = "Unable to open set cover instance file: "
            + instancePath.string();
        return false;
    }

    SetCoverInstance setCover;

    if (!readSetCoverInstance(file, setCover, errorMessage))
    {
        errorMessage = "Invalid set cover instance file '"
            + instancePath.string() + "': " + errorMessage;
        return false;
    }

    instance = ProblemInstance::fromSetCover(std::move(setCover));
    errorMessage.clear();
    return true;
}

std::vector<std::filesystem::path> listProblemInstances(
    ProblemType type,
    const std::filesystem::path& directory
)
{
    switch (type)
    {
    case ProblemType::SetCover:
        return listSetCoverInstances(directory);
    case ProblemType::CombinatorialAuction:
        return listCombinatorialAuctionInstances(directory);
    default:
        return listMISInstances(directory);
    }
}
