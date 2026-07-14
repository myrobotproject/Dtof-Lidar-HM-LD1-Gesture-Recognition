cmake_minimum_required(VERSION 3.16)

project(hm_ld1_gesture_recognition VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(HM_LD1_SDK_ROOT "" CACHE PATH "Path to the Dtof-SSL-HM-LD1-sdk source tree")

if(NOT HM_LD1_SDK_ROOT)
    set(_hm_ld1_sdk_candidate "${CMAKE_CURRENT_LIST_DIR}/../Dtof-SSL-HM-LD1-sdk")
    if(EXISTS "${_hm_ld1_sdk_candidate}/CMakeLists.txt")
        set(HM_LD1_SDK_ROOT "${_hm_ld1_sdk_candidate}" CACHE PATH "Path to the Dtof-SSL-HM-LD1-sdk source tree" FORCE)
    endif()
endif()

if(HM_LD1_SDK_ROOT AND EXISTS "${HM_LD1_SDK_ROOT}/CMakeLists.txt")
    add_subdirectory("${HM_LD1_SDK_ROOT}" "${CMAKE_BINARY_DIR}/hm_ld1_sdk" EXCLUDE_FROM_ALL)
    set(HM_LD1_SDK_TARGET hm_ld1::sdk)
else()
    find_package(hm_ld1_sdk CONFIG REQUIRED)
    set(HM_LD1_SDK_TARGET hm_ld1::sdk)
endif()

add_executable(hm_ld1_frame_stream
    cpp/hm_ld1_frame_stream.cpp
)

target_link_libraries(hm_ld1_frame_stream
    PRIVATE
        ${HM_LD1_SDK_TARGET}
)

install(TARGETS hm_ld1_frame_stream
    RUNTIME DESTINATION bin
)

