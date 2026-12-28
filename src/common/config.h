// Lecture et validation des attributs <config> d'une instance de plugin
#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

namespace robot_devices {

class Config {
 public:
  // quiet : n'émet aucun avertissement (utilisé par nstate/nsensordata, appelés avant init)
  Config(const mjModel* model, int instance, const char* plugin_name, bool quiet = false)
      : model_(model), instance_(instance), plugin_name_(plugin_name), quiet_(quiet) {}

  // Nombre dans [min, max] ; valeur par défaut si la clé est absente
  double Number(const char* key, double fallback, double min, double max);
  int Integer(const char* key, int fallback, int min, int max);
  bool Flag(const char* key, bool fallback);
  // Liste d'exactement fallback.size() nombres
  std::vector<double> Numbers(const char* key, std::vector<double> fallback, double min, double max);
  // Indice du texte dans la liste des choix
  int Choice(const char* key, int fallback, std::initializer_list<const char*> choices);

  // Signale une erreur de configuration : init renverra -1
  void Fail(const std::string& message);
  bool ok() const { return ok_; }

 private:
  std::string Text(const char* key) const;

  const mjModel* model_;
  int instance_;
  const char* plugin_name_;
  bool quiet_;
  bool ok_ = true;
};

// Recherche des éléments du modèle rattachés à une instance (-1 si absent)
int FindSensor(const mjModel* m, int instance);
int FindActuator(const mjModel* m, int instance);

// Graine propre à un élément du modèle, tirée de la graine choisie et de son nom (de son numéro s'il n'en a pas) :
// deux appareils identiques n'ont ni le même bruit ni les mêmes défauts
uint64_t ElementSeed(const mjModel* m, mjtObj type, int id, uint64_t seed);

// Corps à ignorer par les rayons d'un site : le corps porteur, sauf si le site est fixé au monde
inline int ExcludedBody(const mjModel* m, int site) { return m->site_bodyid[site] > 0 ? m->site_bodyid[site] : -1; }

}  // namespace robot_devices
