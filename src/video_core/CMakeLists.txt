# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

add_subdirectory(host_shaders)
add_subdirectory(gpu_logging)

if(LIBVA_FOUND)
    set_source_files_properties(host1x/ffmpeg.cpp
        PROPERTIES COMPILE_DEFINITIONS LIBVA_FOUND=1)
    list(APPEND FFmpeg_LIBRARIES ${LIBVA_LIBRARIES})
endif()

add_library(video_core STATIC
    buffer_cache/buffer_base.h
    buffer_cache/buffer_cache_base.h
    buffer_cache/buffer_cache.cpp
    buffer_cache/buffer_cache.h
    buffer_cache/memory_tracker_base.h
    buffer_cache/storage_descriptor.h
    buffer_cache/tracked_write_stamps.h
    buffer_cache/usage_tracker.h
    buffer_cache/virtual_range_cache.h
    buffer_cache/word_manager.h
    buffer_cache/write_runs.h
    cache_types.h
    capture.h
    cdma_pusher.cpp
    cdma_pusher.h
    compatible_formats.cpp
    compatible_formats.h
    control/channel_state.cpp
    control/channel_state.h
    control/channel_state_cache.cpp
    control/channel_state_cache.h
    control/scheduler.cpp
    control/scheduler.h
    delayed_destruction_ring.h
    dirty_flags.cpp
    dirty_flags.h
    dlss_mode.h
    dlss_replacement.h
    dma_pusher.cpp
    dma_pusher.h
    engines/sw_blitter/blitter.cpp
    engines/sw_blitter/blitter.h
    engines/sw_blitter/converter.cpp
    engines/sw_blitter/converter.h
    engines/const_buffer_info.h
    engines/draw_manager.cpp
    engines/engine_interface.h
    engines/engine_upload.cpp
    engines/engine_upload.h
    engines/fermi_2d.cpp
    engines/fermi_2d.h
    engines/gob_order.h
    engines/gob_writes.h
    engines/kepler_compute.cpp
    engines/kepler_compute.h
    engines/kepler_memory.cpp
    engines/kepler_memory.h
    engines/maxwell_3d.cpp
    engines/maxwell_3d.h
    engines/maxwell_dma.cpp
    engines/maxwell_dma.h
    engines/nx2_reg_replica.h
    engines/nx2_upscale_pick.h
    engines/puller.cpp
    engines/puller.h
    framebuffer_config.cpp
    framebuffer_config.h
    fsr.cpp
    fsr.h
    host1x/codecs/decoder.cpp
    host1x/codecs/decoder.h
    host1x/codecs/h264.cpp
    host1x/codecs/h264.h
    host1x/codecs/vp8.cpp
    host1x/codecs/vp8.h
    host1x/codecs/vp9.cpp
    host1x/codecs/vp9.h
    host1x/codec_types.h
    host1x/ffmpeg.cpp
    host1x/ffmpeg.h
    host1x/control.cpp
    host1x/control.h
    host1x/gpu_device_memory_manager.cpp
    host1x/gpu_device_memory_manager.h
    host1x/h264_packet.h
    host1x/host1x.cpp
    host1x/host1x.h
    host1x/nvdec.cpp
    host1x/nvdec.h
    host1x/nvdec_common.h
    host1x/nx2_video_decoder.cpp
    host1x/nx2_video_decoder.h
    host1x/syncpoint_manager.cpp
    host1x/syncpoint_manager.h
    host1x/vic.cpp
    host1x/vic.h
    macro.cpp
    macro.h
    macro_memo.h
    macro_turing.h
    fence_manager.h
    gpu.cpp
    gpu.h
    gpu_split.cpp
    gpu_split.h
    gpu_thread.cpp
    gpu_thread.h
    gpu_command_completion.h
    guest_memory.h
    invalidation_accumulator.h
    memory_manager.cpp
    memory_handle.h
    memory_manager.h
    mkw_wave_workaround.h
    page_filter.h
    front_qmd.h
    native_qmd.h
    native_query_trace.h
    nx2.h
    nx2_async_readback.h
    nx2_back_cpu.h
    nx2_busy_clock.h
    nx2_gpu_pages.h
    nx2_mode_diag.h
    nx2_mode_gov.h
    nx2_even_present.h
    nx2_mode_pace.h
    nx2_mode_pace_logic.h
    nx2_mode_pace21_logic.h
    nx2_indirect_diag.h
    nx2_indirect_records.h
    nx2_cond_diag.h
    nx2_sync_diag.h
    nx2_hle_render_enable.h
    nx2_hle_direct.h
    nx2_hle_multi_draw.h
    nx2_list_read.h
    nx2_macro_dump.h
    nx2_bug_probe.cpp
    nx2_bug_probe.h
    nx2_pass_dump.cpp
    nx2_pass_dump.h
    nx2_draw_options.h
    nx2_profile.h
    nx2_thread_sampler.h
    nx2_profile_counters.h
    nx2_resident_grid.h
    nx2_read_budget.h
    nx2_stage_api.cpp
    nx2_stage_api.h
    nx2_stage_bind.h
    nx2_stage_draw.h
    nx2_stage_proxy.cpp
    nx2_stage_proxy.h
    nx2_stage_ring.h
    query_cache/fence_operations.h
    nx2_stages.cpp
    nx2_stages.h
    nx2_target_ranges.h
    nx2_uniform_census.h
    present.h
    pte_kind.h
    query_cache/bank_base.h
    query_cache/query_base.h
    query_cache/query_cache_base.h
    query_cache/query_cache.h
    query_cache/query_stream.h
    query_cache/types.h
    query_cache.h
    rasterizer_interface.h
    renderer_base.cpp
    renderer_base.h

    # Null
    renderer_null/null_rasterizer.cpp
    renderer_null/null_rasterizer.h
    renderer_null/renderer_null.cpp
    renderer_null/renderer_null.h

    # Vulkan
    renderer_vulkan/present/anti_alias_pass.h
    renderer_vulkan/present/filters.cpp
    renderer_vulkan/present/filters.h
    renderer_vulkan/present/fsr.cpp
    renderer_vulkan/present/fsr.h
    renderer_vulkan/present/fsr3.cpp
    renderer_vulkan/present/fsr3.h
    renderer_vulkan/present/fxaa.cpp
    renderer_vulkan/present/fxaa.h
    renderer_vulkan/present/hdr_convert.cpp
    renderer_vulkan/present/hdr_convert.h
    renderer_vulkan/present/layer.cpp
    renderer_vulkan/present/layer.h
    renderer_vulkan/present/present_push_constants.h
    renderer_vulkan/present/smaa.cpp
    renderer_vulkan/present/smaa.h
    renderer_vulkan/present/sgsr.cpp
    renderer_vulkan/present/sgsr.h
    renderer_vulkan/present/util.cpp
    renderer_vulkan/present/util.h
    renderer_vulkan/present/shader_indicator.cpp
    renderer_vulkan/present/shader_indicator.h
    renderer_vulkan/present/shader_indicator_sdf.h
    renderer_vulkan/present/window_adapt_pass.cpp
    renderer_vulkan/present/window_adapt_pass.h
    renderer_vulkan/blit_image.cpp
    renderer_vulkan/blit_image.h
    renderer_vulkan/fixed_pipeline_state.cpp
    renderer_vulkan/fixed_pipeline_state.h
    renderer_vulkan/maxwell_to_vk.cpp
    renderer_vulkan/maxwell_to_vk.h
    renderer_vulkan/nx2_desc_secondary.h
    renderer_vulkan/nx2_record_list.h
    renderer_vulkan/nx2_submission_queue.h
    renderer_vulkan/recording_queue.h
    renderer_vulkan/pipeline_helper.h
    renderer_vulkan/pipeline_build_trace.h
    renderer_vulkan/pipeline_statistics.cpp
    renderer_vulkan/pipeline_statistics.h
    renderer_vulkan/renderer_vulkan.h
    renderer_vulkan/renderer_vulkan.cpp
    renderer_vulkan/vk_blit_screen.cpp
    renderer_vulkan/vk_blit_screen.h
    renderer_vulkan/vk_buffer_cache_base.cpp
    renderer_vulkan/vk_buffer_cache.cpp
    renderer_vulkan/vk_buffer_cache.h
    renderer_vulkan/vk_command_pool.cpp
    renderer_vulkan/vk_command_pool.h
    renderer_vulkan/vk_compute_pass.cpp
    renderer_vulkan/vk_compute_pass.h
    renderer_vulkan/vk_compute_pipeline.cpp
    renderer_vulkan/vk_compute_pipeline.h
    renderer_vulkan/vk_descriptor_buffer.cpp
    renderer_vulkan/vk_descriptor_buffer.h
    renderer_vulkan/vk_descriptor_pool.cpp
    renderer_vulkan/vk_descriptor_pool.h
    renderer_vulkan/vk_fence_manager.cpp
    renderer_vulkan/vk_fence_manager.h
    renderer_vulkan/vk_fsr3_upscaler.cpp
    renderer_vulkan/vk_fsr3_upscaler.h
    renderer_vulkan/vk_graphics_pipeline.cpp
    renderer_vulkan/vk_graphics_pipeline.h
    renderer_vulkan/vk_multi_range_buffer.cpp
    renderer_vulkan/vk_multi_range_buffer.h
    renderer_vulkan/vk_master_semaphore.cpp
    renderer_vulkan/vk_master_semaphore.h
    renderer_vulkan/vk_pipeline_cache.cpp
    renderer_vulkan/vk_pipeline_cache.h
    renderer_vulkan/vk_present_manager.cpp
    renderer_vulkan/vk_present_manager.h
    renderer_vulkan/vk_query_cache.cpp
    renderer_vulkan/vk_query_cache.h
    renderer_vulkan/vk_rasterizer.cpp
    renderer_vulkan/vk_rasterizer.h
    renderer_vulkan/rescaling_mask.h
    renderer_vulkan/stage_image_layout.h
    renderer_vulkan/vertex_input_key.h
    renderer_vulkan/vk_render_pass_cache.cpp
    renderer_vulkan/vk_render_pass_cache.h
    renderer_vulkan/vk_resource_pool.cpp
    renderer_vulkan/vk_resource_pool.h
    renderer_vulkan/vk_scheduler.cpp
    renderer_vulkan/vk_scheduler.h
    renderer_vulkan/vk_shader_reuse.cpp
    renderer_vulkan/vk_shader_reuse.h
    renderer_vulkan/vk_shader_util.cpp
    renderer_vulkan/vk_shader_util.h
    renderer_vulkan/vk_staging_buffer_pool.cpp
    renderer_vulkan/vk_staging_buffer_pool.h
    renderer_vulkan/vk_state_tracker.cpp
    renderer_vulkan/vk_state_tracker.h
    renderer_vulkan/vk_swapchain.cpp
    renderer_vulkan/vk_swapchain.h
    renderer_vulkan/vk_texture_cache.cpp
    renderer_vulkan/vk_texture_cache.h
    renderer_vulkan/vk_texture_cache_base.cpp
    renderer_vulkan/vk_turbo_mode.cpp
    renderer_vulkan/vk_turbo_mode.h
    renderer_vulkan/vk_update_descriptor.cpp
    renderer_vulkan/vk_update_descriptor.h
    vulkan_common/vulkan_debug_callback.cpp
    vulkan_common/vulkan_debug_callback.h
    vulkan_common/vulkan_device.cpp
    vulkan_common/vulkan_device.h
    vulkan_common/vulkan_instance.cpp
    vulkan_common/vulkan_instance.h
    vulkan_common/vulkan_library.cpp
    vulkan_common/vulkan_library.h
    vulkan_common/vulkan_memory_allocator.cpp
    vulkan_common/vulkan_memory_allocator.h
    vulkan_common/vulkan_surface.cpp
    vulkan_common/vulkan_surface.h
    vulkan_common/vulkan_wrapper.cpp
    vulkan_common/vulkan_wrapper.h
    vulkan_common/nsight_aftermath_tracker.cpp
    vulkan_common/nsight_aftermath_tracker.h
    vulkan_common/vma.h
    vulkan_common/vulkan.h

    shader_cache.cpp
    shader_cache.h
    shader_environment.cpp
    shader_environment.h
    shader_handle_program.h
    shader_notify.cpp
    shader_notify.h
    smaa_area_tex.h
    smaa_search_tex.h
    surface.cpp
    surface.h
    texture_cache/accelerated_swizzle.cpp
    texture_cache/accelerated_swizzle.h
    texture_cache/decode_bc.cpp
    texture_cache/decode_bc.h
    texture_cache/descriptor_table.h
    texture_cache/formatter.cpp
    texture_cache/eviction_age.h
    texture_cache/formatter.h
    texture_cache/format_lookup_table.cpp
    texture_cache/format_lookup_table.h
    texture_cache/image_base.cpp
    texture_cache/image_base.h
    texture_cache/image_info.cpp
    texture_cache/image_info.h
    texture_cache/image_view_base.cpp
    texture_cache/image_view_base.h
    texture_cache/physical_alias.h
    texture_cache/image_view_info.cpp
    texture_cache/image_view_info.h
    texture_cache/render_targets.h
    texture_cache/samples_helper.h
    texture_cache/texture_cache.cpp
    texture_cache/texture_cache.h
    texture_cache/texture_cache_base.h
    texture_cache/types.h
    texture_cache/util.cpp
    texture_cache/util.h
    textures/astc.h
    textures/astc.cpp
    textures/bcn.cpp
    textures/bcn.h
    textures/decoders.cpp
    textures/decoders.h
    textures/texture.cpp
    textures/texture.h
    textures/workers.cpp
    textures/workers.h
    transform_feedback.cpp
    transform_feedback.h
    video_core.cpp
    video_core.h
)

if (ENABLE_LSFG)
    target_sources(video_core PRIVATE
        frame_gen/lossless_dll.cpp
        frame_gen/lossless_dll.h
        frame_gen/lsfg_translate.cpp
        frame_gen/lsfg_translate.h
        renderer_vulkan/present/frame_gen.cpp
        renderer_vulkan/present/frame_gen.h
        renderer_vulkan/present/fsr3_frame_gen.cpp
        renderer_vulkan/present/fsr3_frame_gen.h
        renderer_vulkan/present/frame_gen_pacer.cpp
        renderer_vulkan/present/frame_gen_pacer.h
        renderer_vulkan/present/nx2_fg_refresh.cpp
        renderer_vulkan/present/nx2_fg_refresh.h
        renderer_vulkan/present/nx2_fg_timing.h
        renderer_vulkan/present/lsfg_alpha.cpp
        renderer_vulkan/present/lsfg_alpha.h
        renderer_vulkan/present/lsfg_beta.cpp
        renderer_vulkan/present/lsfg_beta.h
        renderer_vulkan/present/lsfg_chain.cpp
        renderer_vulkan/present/lsfg_chain.h
        renderer_vulkan/present/lsfg_common.cpp
        renderer_vulkan/present/lsfg_common.h
        renderer_vulkan/present/lsfg_delta.cpp
        renderer_vulkan/present/lsfg_delta.h
        renderer_vulkan/present/lsfg_gamma.cpp
        renderer_vulkan/present/lsfg_gamma.h
        renderer_vulkan/present/lsfg_generate.cpp
        renderer_vulkan/present/lsfg_generate.h
        renderer_vulkan/present/lsfg_mipmaps.cpp
        renderer_vulkan/present/lsfg_mipmaps.h
        renderer_vulkan/present/lsfg_shaders.cpp
        renderer_vulkan/present/lsfg_shaders.h
    )
    target_compile_definitions(video_core PUBLIC HAS_LSFG)
endif()

if (ENABLE_RESHADE)
    set(BUNDLED_FX_DIR ${CMAKE_SOURCE_DIR}/dist/post_shaders)
    set(BUNDLED_FX_HEADER ${CMAKE_CURRENT_BINARY_DIR}/bundled_fx_effects.h)
    file(GLOB BUNDLED_FX_FILES ${BUNDLED_FX_DIR}/*.fx)

    add_custom_command(
        OUTPUT ${BUNDLED_FX_HEADER}
        COMMAND ${CMAKE_COMMAND} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/post_processing/GenerateBundledEffects.cmake
            ${BUNDLED_FX_DIR} ${BUNDLED_FX_HEADER}
        DEPENDS ${BUNDLED_FX_FILES}
    )

    set(BUNDLED_PRESET_DIR ${CMAKE_SOURCE_DIR}/dist/post_presets)
    set(BUNDLED_PRESET_HEADER ${CMAKE_CURRENT_BINARY_DIR}/bundled_fx_presets.h)
    file(GLOB BUNDLED_PRESET_FILES ${BUNDLED_PRESET_DIR}/*.fxp)

    add_custom_command(
        OUTPUT ${BUNDLED_PRESET_HEADER}
        COMMAND ${CMAKE_COMMAND} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/post_processing/GenerateBundledPresets.cmake
            ${BUNDLED_PRESET_DIR} ${BUNDLED_PRESET_HEADER}
        DEPENDS ${BUNDLED_PRESET_FILES}
    )

    target_sources(video_core PRIVATE
        post_processing/fx_chain.cpp
        post_processing/fx_chain.h
        post_processing/fx_compile.cpp
        post_processing/fx_compile.h
        post_processing/fx_effect.cpp
        post_processing/fx_effect.h
        post_processing/fx_preset.cpp
        post_processing/fx_preset.h
        renderer_vulkan/present/post_process.cpp
        renderer_vulkan/present/post_process.h
        ${BUNDLED_FX_HEADER}
        ${BUNDLED_PRESET_HEADER}
    )
    target_include_directories(video_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(video_core PRIVATE reshadefx::reshadefx)
    target_compile_definitions(video_core PUBLIC HAS_RESHADE)
endif()

if (ENABLE_OPENGL)
    target_sources(video_core PRIVATE
        renderer_opengl/present/filters.cpp
        renderer_opengl/present/filters.h
        renderer_opengl/present/fsr.cpp
        renderer_opengl/present/fsr.h
        renderer_opengl/present/fxaa.cpp
        renderer_opengl/present/fxaa.h
        renderer_opengl/present/layer.cpp
        renderer_opengl/present/layer.h
        renderer_opengl/present/present_uniforms.h
        renderer_opengl/present/smaa.cpp
        renderer_opengl/present/smaa.h
        renderer_opengl/present/util.h
        renderer_opengl/present/window_adapt_pass.cpp
        renderer_opengl/present/window_adapt_pass.h
        renderer_opengl/blit_image.cpp
        renderer_opengl/blit_image.h
        renderer_opengl/gl_blit_screen.cpp
        renderer_opengl/gl_blit_screen.h
        renderer_opengl/gl_buffer_cache_base.cpp
        renderer_opengl/gl_buffer_cache.cpp
        renderer_opengl/gl_buffer_cache.h
        renderer_opengl/gl_compute_pipeline.cpp
        renderer_opengl/gl_compute_pipeline.h
        renderer_opengl/gl_device.cpp
        renderer_opengl/gl_device.h
        renderer_opengl/gl_fence_manager.cpp
        renderer_opengl/gl_fence_manager.h
        renderer_opengl/gl_graphics_pipeline.cpp
        renderer_opengl/gl_graphics_pipeline.h
        renderer_opengl/gl_rasterizer.cpp
        renderer_opengl/gl_rasterizer.h
        renderer_opengl/gl_resource_manager.cpp
        renderer_opengl/gl_resource_manager.h
        renderer_opengl/gl_shader_cache.cpp
        renderer_opengl/gl_shader_cache.h
        renderer_opengl/gl_shader_manager.cpp
        renderer_opengl/gl_shader_manager.h
        renderer_opengl/gl_shader_context.h
        renderer_opengl/gl_shader_util.cpp
        renderer_opengl/gl_shader_util.h
        renderer_opengl/gl_state_tracker.cpp
        renderer_opengl/gl_state_tracker.h
        renderer_opengl/gl_staging_buffer_pool.cpp
        renderer_opengl/gl_staging_buffer_pool.h
        renderer_opengl/gl_texture_cache.cpp
        renderer_opengl/gl_texture_cache.h
        renderer_opengl/gl_texture_cache_base.cpp
        renderer_opengl/gl_query_cache.cpp
        renderer_opengl/gl_query_cache.h
        renderer_opengl/maxwell_to_gl.h
        renderer_opengl/renderer_opengl.cpp
        renderer_opengl/renderer_opengl.h
        renderer_opengl/util_shaders.cpp
        renderer_opengl/util_shaders.h
    )
endif()

target_link_libraries(video_core PUBLIC common core)
target_link_libraries(video_core PUBLIC shader_recompiler stb bc_decoder gpu_logging)
if (ENABLE_OPENGL)
    target_link_libraries(video_core PUBLIC glad)
endif()

if (YUZU_USE_EXTERNAL_FFMPEG)
    add_dependencies(video_core ffmpeg-build)
endif()

target_include_directories(video_core PUBLIC ${FFmpeg_INCLUDE_DIR})

target_link_libraries(video_core PRIVATE ${FFmpeg_LIBRARIES})
target_link_options(video_core PRIVATE ${FFmpeg_LDFLAGS})

# AV1 movies of Switch 2 games. The bundled FFmpeg can't decode AV1; without dav1d they need a system
# FFmpeg that can.
set(DAV1D_ROOT "" CACHE PATH "Prefix of a dav1d install to decode AV1 movies with")
if (DAV1D_ROOT)
    find_path(DAV1D_INCLUDE_DIR dav1d/dav1d.h PATHS "${DAV1D_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
    find_library(DAV1D_LIBRARY NAMES dav1d libdav1d.a PATHS "${DAV1D_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    target_sources(video_core PRIVATE host1x/av1_decoder.cpp host1x/av1_decoder.h)
    target_compile_definitions(video_core PRIVATE HAVE_DAV1D)
    target_include_directories(video_core PRIVATE "${DAV1D_INCLUDE_DIR}")
    target_link_libraries(video_core PRIVATE "${DAV1D_LIBRARY}")
endif()

add_dependencies(video_core host_shaders)
target_include_directories(video_core PRIVATE ${HOST_SHADERS_INCLUDE})

target_link_libraries(video_core PRIVATE sirit::sirit)

# Header-only stuff needed by all dependent targets
target_link_libraries(video_core PUBLIC Vulkan::Headers Vulkan::UtilityHeaders GPUOpen::VulkanMemoryAllocator)

if (ENABLE_NSIGHT_AFTERMATH)
    if (NOT DEFINED ENV{NSIGHT_AFTERMATH_SDK})
        message(FATAL_ERROR "Environment variable NSIGHT_AFTERMATH_SDK has to be provided")
    endif()
    if (NOT WIN32)
        message(FATAL_ERROR "Nsight Aftermath doesn't support non-Windows platforms")
    endif()
    target_compile_definitions(video_core PRIVATE HAS_NSIGHT_AFTERMATH)
    target_include_directories(video_core PRIVATE "$ENV{NSIGHT_AFTERMATH_SDK}/include")
endif()

if (MSVC)
    target_compile_options(video_core PRIVATE
        /we4242 # 'identifier': conversion from 'type1' to 'type2', possible loss of data
        /we4244 # 'conversion': conversion from 'type1' to 'type2', possible loss of data
    )
else()
    if (APPLE)
        # error: declaration shadows a typedef in 'interval_base_set<SubType, DomainT, Compare, Interval, Alloc>'
        # error: implicit conversion loses integer precision: 'int' to 'boost::icl::bound_type' (aka 'unsigned char')
        target_compile_options(video_core PRIVATE
            $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-shadow>
            $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-local-typedef>)
    else()
        target_compile_options(video_core PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-Wconversion>)
    endif()

    target_compile_options(video_core PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-sign-conversion>)

    # xbyak
    set_source_files_properties(macro/macro_jit_x64.cpp PROPERTIES COMPILE_OPTIONS "-Wno-conversion;-Wno-shadow")

    # Get around GCC failing with intrinsics in Debug
    if (CXX_GCC AND CMAKE_BUILD_TYPE MATCHES "Debug")
        set_source_files_properties(host1x/vic.cpp PROPERTIES COMPILE_OPTIONS "-O2")
    endif()
endif()

if (ENABLE_OPENGL)
    target_compile_definitions(video_core PUBLIC HAS_OPENGL)
endif()

if (ARCHITECTURE_x86_64)
    target_link_libraries(video_core PUBLIC xbyak::xbyak)
endif()

if (ARCHITECTURE_x86_64 OR ARCHITECTURE_arm64)
    target_link_libraries(video_core PRIVATE dynarmic::dynarmic)
endif()

if (ANDROID AND ARCHITECTURE_arm64)
    target_link_libraries(video_core PRIVATE adrenotools)
endif()

# Only Streamline's MIT-licensed headers are compiled in and nothing of NVIDIA's is linked or
# copied: sl.interposer.dll and the DLSS plugins are loaded at run time from the user's PC.
if (ENABLE_NVIDIA_DLSS)
    AddJsonPackage(NAME streamline DOWNLOAD_ONLY)
    target_sources(video_core PRIVATE
        renderer_vulkan/vk_streamline_dlss.cpp
        renderer_vulkan/vk_streamline_dlss.h
        vulkan_common/streamline.cpp
        vulkan_common/streamline.h
        vulkan_common/streamline_api.h
    )
    target_include_directories(video_core PRIVATE "${streamline_SOURCE_DIR}/include")
    target_link_libraries(video_core PRIVATE version wintrust crypt32)
    target_compile_definitions(video_core PUBLIC ENABLE_NVIDIA_DLSS)
endif()

create_target_directory_groups(video_core)
