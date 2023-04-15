#ifndef UTILS_H
#define UTILS_H

#include <string>
#include <map>
#include <Eigen/Dense> // Include the Eigen library for array operations

Eigen::ArrayXi varange(const Eigen::ArrayXi &x, int n);

double find_nearest(const Eigen::VectorXd &array, double key, const std::string &mode, int maxi = 10000, int mini = 0);

template<typename TKey, typename TValue>
TKey get_key_from_value(const std::map<TKey, TValue> &dict, const TValue &value);

void uncompress_genome(const std::string &path);

#endif // UTILS_H
