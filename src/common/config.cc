#include "common/config.h"

#include <cmath>
#include <cstdlib>
#include <sstream>

#include "common/random.h"

namespace robot_devices {

std::string Config::Text(const char* key) const {
  const char* raw = mj_getPluginConfig(model_, instance_, key);
  if (!raw) return "";
  std::string text(raw);
  const size_t first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

void Config::Fail(const std::string& message) {
  ok_ = false;
  if (!quiet_) mju_warning("%s: %s", plugin_name_, message.c_str());
}

std::vector<double> Config::Numbers(const char* key, std::vector<double> fallback, double min, double max) {
  const std::string text = Text(key);
  if (text.empty()) return fallback;

  std::vector<double> values;
  std::istringstream stream(text);
  std::string token;
  while (stream >> token) {
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || !(value >= min && value <= max)) {
      std::ostringstream message;
      message << "'" << key << "' has invalid value '" << token << "', expected a number in [" << min << ", " << max << "]";
      Fail(message.str());
      return fallback;
    }
    values.push_back(value);
  }
  if (values.size() != fallback.size()) {
    std::ostringstream message;
    message << "'" << key << "' expects " << fallback.size() << " value(s), got " << values.size();
    Fail(message.str());
    return fallback;
  }
  return values;
}

double Config::Number(const char* key, double fallback, double min, double max) {
  return Numbers(key, {fallback}, min, max)[0];
}

int Config::Integer(const char* key, int fallback, int min, int max) {
  const double value = Number(key, fallback, min, max);
  if (value != std::floor(value)) {
    Fail(std::string("'") + key + "' must be an integer");
    return fallback;
  }
  return static_cast<int>(value);
}

bool Config::Flag(const char* key, bool fallback) {
  return Choice(key, fallback ? 1 : 0, {"0", "1", "false", "true"}) % 2 == 1;
}

int Config::Choice(const char* key, int fallback, std::initializer_list<const char*> choices) {
  const std::string text = Text(key);
  if (text.empty()) return fallback;
  int index = 0;
  std::string list;
  for (const char* choice : choices) {
    if (text == choice) return index;
    list += (index++ ? ", " : "") + std::string(choice);
  }
  Fail(std::string("'") + key + "' has invalid value '" + text + "', expected one of: " + list);
  return fallback;
}

int FindSensor(const mjModel* m, int instance) {
  for (int i = 0; i < m->nsensor; i++) {
    if (m->sensor_plugin[i] == instance) return i;
  }
  return -1;
}

int FindActuator(const mjModel* m, int instance) {
  for (int i = 0; i < m->nactuator; i++) {
    if (m->actuator_plugin[i] == instance) return i;
  }
  return -1;
}

uint64_t ElementSeed(const mjModel* m, mjtObj type, int id, uint64_t seed) {
  uint64_t hash = Mix(seed);
  const char* name = mj_id2name(m, type, id);
  if (!name || !*name) return Mix(hash ^ static_cast<uint64_t>(id));
  for (; *name; name++) hash = Mix(hash ^ static_cast<unsigned char>(*name));
  return hash;
}

}  // namespace robot_devices
