# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file Copyright.txt or https://cmake.org/licensing for details.

cmake_minimum_required(VERSION ${CMAKE_VERSION}) # this file comes with cmake

# If CMAKE_DISABLE_SOURCE_CHANGES is set to true and the source directory is an
# existing directory in our source tree, calling file(MAKE_DIRECTORY) on it
# would cause a fatal error, even though it would be a no-op.
if(NOT EXISTS "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-src")
  file(MAKE_DIRECTORY "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-src")
endif()
file(MAKE_DIRECTORY
  "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-build"
  "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-subbuild/vulkanmemoryallocator-populate-prefix"
  "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-subbuild/vulkanmemoryallocator-populate-prefix/tmp"
  "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-subbuild/vulkanmemoryallocator-populate-prefix/src/vulkanmemoryallocator-populate-stamp"
  "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-subbuild/vulkanmemoryallocator-populate-prefix/src"
  "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-subbuild/vulkanmemoryallocator-populate-prefix/src/vulkanmemoryallocator-populate-stamp"
)

set(configSubDirs )
foreach(subDir IN LISTS configSubDirs)
    file(MAKE_DIRECTORY "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-subbuild/vulkanmemoryallocator-populate-prefix/src/vulkanmemoryallocator-populate-stamp/${subDir}")
endforeach()
if(cfgdir)
  file(MAKE_DIRECTORY "C:/labsCG/lab4/lab4/out/build/x64-debug/_deps/vulkanmemoryallocator-subbuild/vulkanmemoryallocator-populate-prefix/src/vulkanmemoryallocator-populate-stamp${cfgdir}") # cfgdir has leading slash
endif()
