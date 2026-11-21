
function(diver_compile_shaders OUTPUT_VAR SHADER_DIR)

    file(GLOB_RECURSE SHADER_SOURCES
        CONFIGURE_DEPENDS
        "${SHADER_DIR}/*.vert"
        "${SHADER_DIR}/*.frag"
        "${SHADER_DIR}/*.comp"
        "${SHADER_DIR}/*.geom"
        "${SHADER_DIR}/*.tesc"
        "${SHADER_DIR}/*.tese"
    )

    set(GENERATED_SHADERS "")

    foreach(SHADER IN LISTS SHADER_SOURCES)

        file(RELATIVE_PATH SHADER_REL
            "${SHADER_DIR}"
            "${SHADER}"
        )

        set(SHADER_OUTPUT
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/$<CONFIG>/${SHADER_REL}.spv.inc"
        )

        set(SHADER_DEPFILE
            "${SHADER_OUTPUT}.d"
        )

        get_filename_component(OUTPUT_DIR
            "${SHADER_OUTPUT}"
            DIRECTORY
        )

        add_custom_command(
            OUTPUT "${SHADER_OUTPUT}"

            COMMAND "${CMAKE_COMMAND}" -E make_directory
                "${OUTPUT_DIR}"

            COMMAND Vulkan::glslc
                --target-env=vulkan1.3
                $<$<CONFIG:Debug>:-g>
                $<$<CONFIG:Release>:-O>
                $<$<CONFIG:RelWithDebInfo>:-O>
                $<$<CONFIG:MinSizeRel>:-Os>
                -I "${SHADER_DIR}"
                -mfmt=num
                -MD
                -MF "${SHADER_DEPFILE}"
                "${SHADER}"
                -o "${SHADER_OUTPUT}"

            DEPENDS
                "${SHADER}"
                Vulkan::glslc

            DEPFILE "${SHADER_DEPFILE}"

            COMMENT "Compiling Vulkan shader: ${SHADER} (Vulkan SDK glslc)"

            VERBATIM
            COMMAND_EXPAND_LISTS
        )

        list(APPEND GENERATED_SHADERS
            "${SHADER_OUTPUT}"
        )

    endforeach()

    set(${OUTPUT_VAR}
        "${GENERATED_SHADERS}"
        PARENT_SCOPE
    )

endfunction()
