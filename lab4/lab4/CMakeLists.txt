cmake_minimum_required(VERSION 3.20)
include(FetchContent)

project(lab4 LANGUAGES C CXX)

add_executable(${PROJECT_NAME}
	source/main.cpp
	source/graphics_internal.cpp
	source/application.cpp
	source/vk_utils.cpp   # лаб. 3: буферы в видеопамяти, одноразовые команды gpu
	source/texture.cpp    # лаб. 3: загрузка текстур, мип-уровни, сэмплер
)

# SHADER_DIR / TEXTURE_DIR: абсолютные пути к папкам shaders/ и textures/ (подставляет CMake),
# поэтому программа находит файлы, из какой бы папки её ни запускали
target_compile_definitions(${PROJECT_NAME} PRIVATE
	SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders/"
	TEXTURE_DIR="${CMAKE_SOURCE_DIR}/textures/"
)

# GLFW не должен подключать заголовки OpenGL
target_compile_definitions(${PROJECT_NAME} PRIVATE GLFW_INCLUDE_NONE)

# консоль НЕ отключаем: в ней видны сообщения об ошибках
if(MSVC)
	target_compile_options(${PROJECT_NAME} PRIVATE /W3 /utf-8)
	set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT ${PROJECT_NAME})
else()
	target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
endif()
if(WIN32)
	target_compile_definitions(${PROJECT_NAME} PRIVATE _USE_MATH_DEFINES NOMINMAX)
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES CXX_STANDARD_REQUIRED TRUE CXX_STANDARD 20)

FetchContent_Declare(
	glfw
	GIT_REPOSITORY https://github.com/glfw/glfw.git
	GIT_TAG 3.5.1
)

FetchContent_Declare(
	vk-bootstrap
	GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
	GIT_TAG v1.4.321
)

FetchContent_Declare(
	VulkanMemoryAllocator
	GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
	GIT_TAG v3.4.0
)

FetchContent_Declare(
	imgui
	GIT_REPOSITORY https://github.com/ocornut/imgui.git
	GIT_TAG v1.92.9
)

# stb: однофайловые библиотеки; нужен stb_image.h (загрузка png/jpeg). у stb нет CMake-проекта,
# поэтому он только скачивается, а подключается include-папкой
FetchContent_Declare(
	stb
	GIT_REPOSITORY https://github.com/nothings/stb.git
	GIT_TAG 8e2e85e5574aacda369c9faa558e9ebde73d8c98
)

# заголовки Vulkan скачиваем той же версии, что нужна vk-bootstrap: со старым Vulkan SDK
# сборка иначе падает с ошибками вида "VkPushConstantsInfo does not name a type"
FetchContent_Declare(
	vulkan-headers
	GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
	GIT_TAG v1.4.321
)
FetchContent_MakeAvailable(vulkan-headers)
set(Vulkan_INCLUDE_DIR "${vulkan-headers_SOURCE_DIR}/include" CACHE PATH "" FORCE)

# где искать Vulkan SDK (vulkan-1.lib и glslc): переменная VULKAN_SDK, иначе C:/labsCG
if(WIN32 AND NOT DEFINED ENV{VULKAN_SDK} AND EXISTS "C:/labsCG/Lib/vulkan-1.lib")
	set(ENV{VULKAN_SDK} "C:/labsCG")
endif()
find_package(Vulkan)
if(NOT Vulkan_FOUND)
	message(FATAL_ERROR "Vulkan SDK не найден. Установите его с https://vulkan.lunarg.com/sdk/home и перезапустите Visual Studio")
endif()

set(GLFW_LIBRARY_TYPE STATIC)
set(GLFW_BUILD_EXAMPLES OFF)
set(GLFW_BUILD_TESTS OFF)
set(GLFW_BUILD_DOCS OFF)

FetchContent_MakeAvailable(
	glfw
	vk-bootstrap
	VulkanMemoryAllocator
	imgui
	stb
)

target_link_libraries(${PROJECT_NAME} PRIVATE
	glfw
	Vulkan::Vulkan
	vk-bootstrap::vk-bootstrap
	GPUOpen::VulkanMemoryAllocator
)

target_include_directories(${PROJECT_NAME} PRIVATE ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends ${stb_SOURCE_DIR})
target_sources(${PROJECT_NAME} PRIVATE
	${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
	${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
	${imgui_SOURCE_DIR}/imgui.cpp
	${imgui_SOURCE_DIR}/imgui_draw.cpp
	${imgui_SOURCE_DIR}/imgui_tables.cpp
	${imgui_SOURCE_DIR}/imgui_widgets.cpp
	${imgui_SOURCE_DIR}/imgui_demo.cpp
)

# компиляция шейдеров
# glslc берём из vulkan sdk (путь из CMakePresets.json), иначе ищем в PATH
if(Vulkan_GLSLC_EXECUTABLE)
	set(GLSLC_FOUND ${Vulkan_GLSLC_EXECUTABLE})
else()
	find_program(GLSLC_FOUND glslc)
endif()
if(NOT GLSLC_FOUND)
	message(FATAL_ERROR "glslc не найден: он входит в Vulkan SDK (папка Bin)")
else()
	set(_SHADER_BINARIES)

	macro(compile_shader SHADER_FILE)
		set(SHADER_SOURCE ${CMAKE_SOURCE_DIR}/shaders/${SHADER_FILE})
		set(SHADER_BINARY ${SHADER_FILE}.spv)
		set(SHADER_BINARY_PATH ${CMAKE_SOURCE_DIR}/shaders/${SHADER_BINARY})

		add_custom_command(
			OUTPUT ${SHADER_BINARY_PATH}
			COMMAND ${GLSLC_FOUND} ${SHADER_SOURCE} -o ${SHADER_BINARY_PATH}
			DEPENDS ${SHADER_SOURCE}
			COMMENT "Compiling ${SHADER_FILE} shader"
		)

		list(APPEND _SHADER_BINARIES ${SHADER_BINARY_PATH})
	endmacro()

	# шейдеры лабораторной работы 3
	compile_shader(lit.vert)
	compile_shader(lit.frag)
	compile_shader(gizmo.vert)
	compile_shader(gizmo.frag)
	compile_shader(shadow.vert)   # лаб. 4: теневой проход

	add_custom_target(shaders DEPENDS ${_SHADER_BINARIES})
	add_dependencies(${PROJECT_NAME} shaders)
endif()
