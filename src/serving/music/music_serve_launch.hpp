#ifndef GUFO_SERVING_MUSIC_MUSIC_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_MUSIC_MUSIC_SERVE_LAUNCH_HPP_

// `gufo serve` for the music modality: its configuration and launcher, run
// by `RunServer` (src/serving/launch/serve_launch.hpp).
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "src/serving/launch/serve_config.hpp"

namespace gufo::server {

/// `gufo serve music`.
struct MusicServeConfig {
  std::filesystem::path model;
  std::filesystem::path root = "music-jobs";
  std::uint64_t ttl_seconds = 3600;
  std::vector<std::string> served_model_names;
};

class ServeLaunchContext;

/// Validates `config`, parses the provider options and loads the music
/// service into `context`; nullopt when the server should start, or the
/// result to return after the error was reported.
std::optional<ServeResult> LaunchMusicServer(ServeLaunchContext& context,
                                             MusicServeConfig& config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_MUSIC_MUSIC_SERVE_LAUNCH_HPP_
