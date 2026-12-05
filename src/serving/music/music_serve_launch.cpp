#include "src/serving/music/music_serve_launch.hpp"

#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/ext/music.hpp"
#include "src/serving/api/music_api.hpp"
#include "src/serving/launch/provider_option_selection.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

namespace gufo::server {
std::optional<ServeResult> LaunchMusicServer(ServeLaunchContext& context,
                                             MusicServeConfig& config) {
  auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!context.PrepareServerOptions("music"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for music server\n";
    return ServeResult{.exit_code = 2};
  }
  if (config.ttl_seconds == 0 || config.ttl_seconds > 31536000) {
    std::cerr << "Error: --ttl must be in [1, 31536000]\n";
    return ServeResult{.exit_code = 2};
  }
  const ext::MusicProvider* provider =
      ext::ProbeMusicProvider(config.model.string());
  if (provider == nullptr || provider->create_with_options == nullptr) {
    std::cerr << "Error: no music model in this build claims "
              << config.model.string() << '\n';
    return ServeResult{.exit_code = 2};
  }
  ext::MusicRunnerOptions runner_options;
  runner_options.model_root = config.model.string();
  try {
    runner_options.options =
        SelectProviderOptions(context.registry(), ext::kMusicServeCommand,
                              *provider_options, provider->id);
  } catch (const std::invalid_argument& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return ServeResult{.exit_code = 2};
  }
  const auto& names = config.served_model_names;
  ModelLoadLog load_log(provider->id, config.model);
  std::string error;
  auto runner = provider->create_with_options(runner_options, &error);
  if (!runner) {
    std::cerr << "Error loading music model " << provider->id << ": " << error
              << '\n';
    return ServeResult{.exit_code = 1};
  }
  context.services().music = std::make_shared<MusicService>(
      std::move(runner),
      MusicServiceOptions{
          .storage_root = config.root,
          .ttl = std::chrono::seconds(
              static_cast<std::chrono::seconds::rep>(config.ttl_seconds)),
          .queue_capacity = 4,
          .model_id = names.empty() ? std::string() : names.front(),
          .model_aliases = ModelAliases(names),
      });
  if (!context.services().music->ready()) {
    std::cerr << "Error enabling music service: "
              << context.services().music->initialization_error() << '\n';
    return ServeResult{.exit_code = 1};
  }
  load_log.Complete("model=" + context.services().music->model_id() +
                    " provider=" + provider->id +
                    " root=" + config.root.string());
  return std::nullopt;
}

}  // namespace gufo::server
