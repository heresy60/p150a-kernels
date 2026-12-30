// Counting and printing for the C++ tests. Used by one program each, so everything is in this file.
#pragma once
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <typeinfo>

#include <cxxabi.h>

namespace test {
    inline int checks = 0, failed = 0;

    inline bool check(const std::string& name, bool good, const std::string& note = "") {
        std::cout << (good ? "PASS " : "FAIL ") << name << (note.empty() ? "" : " | " + note) << std::endl;
        ++checks, failed += !good;
        return good;
    }

    // f has to throw exactly E, not a class derived from it, and the message has to contain `part`. Returns the message.
    template <class E>
    std::string refused(const std::string& name, const std::function<void()>& f, const std::string& part = "") {
        std::string kind = "nothing thrown", what;
        bool right = false;
        try {
            f();
        } catch (const std::exception& e) {
            int status = 0;
            char* text = abi::__cxa_demangle(typeid(e).name(), nullptr, nullptr, &status);
            kind = text ? text : typeid(e).name(), what = e.what(), right = typeid(e) == typeid(E);
            std::free(text);
        }
        check(name, right && what.find(part) != std::string::npos, kind + ": " + what.substr(0, 160));
        return what;
    }

    inline int finish() {
        std::cout << "checks " << checks << " failed " << failed << std::endl;
        return failed != 0;
    }
}  // namespace test
