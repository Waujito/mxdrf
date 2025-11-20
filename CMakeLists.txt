cmake_minimum_required(VERSION 3.14)

project(mxdrf
	VERSION 1.0
)

add_compile_options(-fsanitize=address,alignment,bool,bounds,enum,float-cast-overflow,float-divide-by-zero,integer-divide-by-zero,leak,nonnull-attribute,null,object-size,return,returns-nonnull-attribute,shift,signed-integer-overflow,undefined,unreachable,vla-bound,vptr -ggdb3)
add_link_options(-fsanitize=address,alignment,bool,bounds,enum,float-cast-overflow,float-divide-by-zero,integer-divide-by-zero,leak,nonnull-attribute,null,object-size,return,returns-nonnull-attribute,shift,signed-integer-overflow,undefined,unreachable,vla-bound,vptr -ggdb3)

if (STATIC_LIBRARY)
	add_library(mxdrf STATIC)
else()
	add_library(mxdrf SHARED)
endif()

target_sources(mxdrf
	PUBLIC
	src/tensor.c
	src/shape.c
	src/add_operator.c
	src/mul_operator.c
	PRIVATE
	src/mxdrf.c 
)

if (NOT MSVC)
	target_compile_options(mxdrf PRIVATE -fvisibility=hidden)
endif()

target_compile_options(mxdrf PRIVATE -fvisibility=hidden)

target_include_directories(mxdrf 
	PUBLIC
	"${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(mxdrf PROPERTIES PUBLIC_HEADER
	include/mxdrf.h
	include/tensor.h
	include/types.h
)

install (TARGETS mxdrf)


if (NOT NO_TESTING)
	set(CMAKE_CXX_STANDARD 23)
	set(CMAKE_CXX_STANDARD_REQUIRED ON)

	set(INSTALL_GTEST OFF)


	include(FetchContent)
	FetchContent_Declare(
		googletest
		URL https://github.com/google/googletest/archive/refs/tags/v1.16.0.zip
		DOWNLOAD_EXTRACT_TIMESTAMP 1
	)
	# For Windows: Prevent overriding the parent project's compiler/linker settings
	set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
	FetchContent_MakeAvailable(googletest)


	enable_testing()

	add_executable(
		mxdrf_test 
		tests/mxdrf_interface.cc
	)
	target_link_libraries(mxdrf_test  
		PRIVATE mxdrf
		GTest::gtest_main
	)

	add_test(
		NAME mxdrf_test
		COMMAND $<TARGET_FILE:mxdrf_test>
	)

	include(GoogleTest)
	gtest_discover_tests(mxdrf_test)
endif (NOT NO_TESTING)
