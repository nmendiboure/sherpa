#ifndef GENOME_H
#define GENOME_H

#include <iostream>
#include <string>
#include <map>
#include <fstream>
#include <sstream>
#include <boost/biostreams/filtering_stream.hpp>
#include <boost/biostreams/filter/gzip.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/archive/binary_iarchive.hpp>
#include "utils/regex.hpp" // Replace this with the actual header file for regex functions from your project

class Genome {
public:
    // Constructor
    Genome(const std::string &name, const std::string &read_format, const std::string &description = "");

    // Import chromosome sequences from a file
    void import_chr_sequences(const std::string &path);

    // Save the Genome object to a binary file using Boost serialization
    void write_binary(const std::string &path);

    // Load a Genome object from a binary file using Boost serialization
    static Genome read_binary(const std::string &path);

private:
    std::string name;
    std::string description;
    std::string read_format;
    std::map<std::string, std::pair<std::string, std::string>> chr_sequences;
};

#endif // GENOME_H
