# Embedded graphics shaders

The files here are editable GLSL. The renderer loads the precompiled arrays, so users do not need a shader compiler on the console. These arrays belong to Mariachii’s renderer and interface. They are separate from the shader cache created on a player’s console while running software. The release exporter rejects raw SPIR-V files and frame captures. Use the following commands from the repository root.

```sh
python3 tools/build_gpu_shaders.py --check
# After editing one shader, regenerate its own array and check the full set.
python3 tools/build_gpu_shaders.py --write kBcEncoderSpv
python3 tools/build_gpu_shaders.py --check
```

The check recompiles and validates the eight renderer modules and seven interface modules. It compares every byte, including the generator ID, against the arrays in the tree. The reference tools are glslangValidator 16.6.0, shaderc glslc 2026.4 and SPIRV-Tools 2026.4. Other versions can generate different bytes. Review any change before updating an array. The script lists all module names with `--help` and stores their exact compiler flags in `SHADERS`.

| Editable source | Embedded array | Use |
| --- | --- | --- |
| [astc_decoder.comp](astc_decoder.comp) | `kAstcDecoderSpv` | Decode texture blocks and place layers in an atlas |
| [bc_encoder.comp](bc_encoder.comp) | `kBcEncoderSpv` | Read each tile and encode BC1 or BC3 |
| [mesh_ind_prep.comp](mesh_ind_prep.comp) | `kMeshIndPrepSpv` | Prepare indirect commands in `parallel_recorder_init.cpp` |
| [mesh_dist_atomic.comp](mesh_dist_atomic.comp) | `kMeshDistAtomicSpv` | Assign mesh output space across draws |
| [test.vert](test.vert) and [test.frag](test.frag) | `kTestVertSpv` and `kTestFragSpv` | Draw the diagnostic triangle |

The ASTC decoder and BC encoder implement the [Khronos Data Format Specification 1.4](https://registry.khronos.org/DataFormat/specs/1.4/dataformat.1.4.html). Their [scalar counterparts](../texture_codec.cpp) also run on the fallback path. Compact images up to 65,536 texels and 1,024 blocks across all layers retain direct storage. Linear textures use UNORM16 with the sampler precision and an exact white endpoint. Encoded sRGB textures retain 8-bit channels until sampling applies the transfer function. Larger eligible images use block compression. The BC3 pass stores four interpolated RGB colors and an independent alpha range per 4×4 block. Like other BC3 encoders, it is lossy.

Run the `mariachii_texture_codec_cpu` and `mariachii_texture_codec_gpu` tests to check partial mips, packed layers, color modes, malformed blocks and atlas guard pixels. The GPU test also takes optional 2D LDR ASTC files for extended local checks.

The other two compute sources live [one directory up](../). The interface sources live under [ui/shaders](../../ui/shaders/). These are Mariachii’s own render and display modules. No captured application shaders are needed.
