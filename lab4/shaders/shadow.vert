#version 450 core

// лаб. 4: вершинный шейдер теневого прохода. фрагментного шейдера нет: нужна только глубина,
// её записывает сам растеризатор

// set = 0, binding = 0: вместо данных сцены - буфер с одной матрицей проекции света
// (ортографическая * lookAt для солнца, перспективная * lookAt для прожектора)
layout(std140, set = 0, binding = 0) uniform ShadowUniforms {
    mat4 shadow_projection;
};

// set = 1, binding = 0: тот же динамический буфер моделей, что и в основном проходе.
// нужна только матрица модели - первое поле структуры
layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
};

layout(location = 0) in vec3 in_position;

void main() {
    gl_Position = shadow_projection * model * vec4(in_position, 1.0);
}
