#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli::pull {

struct Variant {
  std::string format;
  std::string repo;
  std::string rev = "main";
  std::string path;
  std::string dest;
  std::string sha256;
  std::uint64_t bytes = 0;
};

struct ArchPick {
  std::string arch;
  std::string format;
};

struct Component {
  std::string name;
  std::string default_format;
  std::vector<Variant> variants;
  std::vector<ArchPick> auto_pack;
};

struct Recipe {
  std::string name;
  std::string description;
  std::string license_name;
  std::string license_url;
  std::vector<Component> components;
};

struct Item {
  const Component* component = nullptr;
  const Variant* variant = nullptr;
};

std::vector<Recipe> parse_recipes(std::string_view json);

const Recipe& find_recipe(const std::vector<Recipe>& recipes, std::string_view name);

Item select(const Recipe& recipe, const Component& component, std::string_view format);

std::string arch_name(int cc);

std::string resolve_format(const Component& component, std::string_view explicit_format, std::string_view arch);

std::filesystem::path child_path(const std::filesystem::path& root, std::string_view dest);

std::string endpoint(std::string_view raw);
std::string variant_url(std::string_view endpoint_root, const Variant& v);
bool existing_matches(const Variant& variant, const std::filesystem::path& dest);
void verify_part(const Variant& variant, const std::filesystem::path& part);

std::string human_bytes(std::uint64_t bytes);

std::filesystem::path recipes_path();

int run(const std::vector<std::string>& args);

}
