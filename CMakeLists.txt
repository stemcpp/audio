cmake_minimum_required(VERSION 3.21)
project(stem_audio VERSION 1.0.0 LANGUAGES CXX)

option(STEM_AUDIO_NO_EXCEPTIONS_RTTI "Compile stem_audio without C++ exceptions and RTTI" OFF)
option(STEM_AUDIO_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in stem_audio" ${PROJECT_IS_TOP_LEVEL})
option(STEM_AUDIO_BUILD_TESTS "Build stem_audio unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel" CACHE PATH "Local keel checkout")
    endif()
    if(STEM_AUDIO_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        c9930aa5887865c84c64091fdee76207a967f14b
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET stem::interp)
    find_package(stem_interp QUIET CONFIG)
    if(TARGET stem::stem_interp AND NOT TARGET stem::interp)
        add_library(stem::interp ALIAS stem::stem_interp)
    endif()
endif()
if(NOT TARGET stem::interp)
    include(FetchContent)
    set(STEM_INTERP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../interp/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_INTERP)
        set(FETCHCONTENT_SOURCE_DIR_STEM_INTERP "${CMAKE_CURRENT_SOURCE_DIR}/../interp" CACHE PATH "Local stem_interp checkout")
    endif()
    if(STEM_AUDIO_NO_EXCEPTIONS_RTTI)
        set(STEM_INTERP_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        stem_interp
        GIT_REPOSITORY https://github.com/stemcpp/interp.git
        GIT_TAG        3cbbc691ae3f6a9b183e639829962e5549b617a6
    )
    FetchContent_MakeAvailable(stem_interp)
endif()

if(NOT TARGET keel::fft)
    find_package(keel_fft QUIET CONFIG)
    if(TARGET keel::keel_fft AND NOT TARGET keel::fft)
        add_library(keel::fft ALIAS keel::keel_fft)
    endif()
endif()
if(NOT TARGET keel::fft)
    include(FetchContent)
    set(KEEL_FFT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../fft" CACHE PATH "Local keel_fft checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft" CACHE PATH "Local keel_fft checkout")
    endif()
    if(STEM_AUDIO_NO_EXCEPTIONS_RTTI)
        set(KEEL_FFT_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel_fft
        GIT_REPOSITORY https://github.com/keelcpp/fft.git
        GIT_TAG        f4875864b6bf0589da025be3d5bf5ae9f1915f81
    )
    FetchContent_MakeAvailable(keel_fft)
endif()

add_library(stem_audio STATIC
    src/scales.cpp
    src/descriptors.cpp
    src/features.cpp
    src/cepstral.cpp
    src/pitch.cpp
    src/units_layouts.cpp
    src/weighting.cpp
    src/loudness.cpp
)
add_library(stem::audio ALIAS stem_audio)

target_link_libraries(stem_audio
    PUBLIC  keel::keel
    PRIVATE stem::interp keel::fft
)

target_compile_features(stem_audio PUBLIC cxx_std_20)
set_target_properties(stem_audio PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(stem_audio PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    if(STEM_AUDIO_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(stem_audio PUBLIC /EHs-c- /GR-)
        target_compile_definitions(stem_audio PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(STEM_AUDIO_NO_EXCEPTIONS_RTTI)
        target_compile_options(stem_audio PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(STEM_AUDIO_BUILD_TESTS)
    enable_testing()
endif()

keel_enforce_guidelines(stem_audio
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    STANDALONE_HEADERS ${STEM_AUDIO_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${STEM_AUDIO_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS stem_audio EXPORT stem_audioTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/stem DESTINATION include)
install(EXPORT stem_audioTargets
    FILE stem_audioTargets.cmake
    NAMESPACE stem::
    DESTINATION lib/cmake/stem_audio
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stem_audioConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_audioConfig.cmake"
    INSTALL_DESTINATION lib/cmake/stem_audio
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/stem_audioConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/stem_audioConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_audioConfigVersion.cmake"
    DESTINATION lib/cmake/stem_audio
)

if(STEM_AUDIO_BUILD_TESTS)
    enable_testing()

    add_executable(test_audio tests/test_audio.cpp)
    target_link_libraries(test_audio PRIVATE stem::audio)
    keel_enforce_guidelines(test_audio
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
        WARNINGS ON
        WARNINGS_AS_ERRORS ${STEM_AUDIO_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_audio COMMAND test_audio)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
