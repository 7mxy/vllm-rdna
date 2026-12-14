"""CPU-only ELF/bundle section comparison; no dynamic loading or GPU access."""
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent


def sections(data):
    if data[:6] != b"\x7fELF\x02\x01":
        raise RuntimeError("Expected little-endian ELF64")
    table = struct.unpack_from("<Q", data, 40)[0]
    entry_size, count, names_index = struct.unpack_from("<HHH", data, 58)
    if entry_size != 64 or not 0 < count < 4096:
        raise RuntimeError("Unsupported ELF section table")
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, table+i*entry_size) for i in range(count)]
    names_header = headers[names_index]
    names = data[names_header[4]:names_header[4]+names_header[5]]
    result = {}
    for header in headers:
        name = names[header[0]:].split(b"\0", 1)[0].decode()
        # NOBITS sections have no file payload.
        if header[1] != 8:
            result[name] = data[header[4]:header[4]+header[5]]
    return result


def device_elf(fatbin):
    if fatbin.startswith(b"\x7fELF"):
        return "direct-ELF", fatbin
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    if not fatbin.startswith(magic):
        raise RuntimeError("Unexpected fatbin format: " + fatbin[:24].hex())
    position = len(magic)
    count = struct.unpack_from("<Q", fatbin, position)[0]
    position += 8
    if not 0 < count < 64:
        raise RuntimeError("Invalid offload bundle count")
    matches = []
    for _ in range(count):
        offset, size, length = struct.unpack_from("<QQQ", fatbin, position)
        position += 24
        target = fatbin[position:position+length].decode()
        position += length
        if "gfx1030" in target:
            matches.append((target, fatbin[offset:offset+size]))
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one gfx1030 image")
    return matches[0]


records = []
images = []
for revision in ("a1", "a2"):
    library = ROOT / ("build-register-"+revision) / ("kp_mm_register_"+revision+".so")
    binary = library.read_bytes()
    fat = sections(binary)[".hip_fatbin"]
    target, image = device_elf(fat)
    if struct.unpack_from("<H", image, 18)[0] != 224:
        raise RuntimeError("Offload image is not AMDGPU ELF")
    device_sections = sections(image)
    text = device_sections[".text"]
    descriptors = device_sections.get(".rodata", b"")
    records.append(dict(revision=revision, library=str(library), target=target,
                        whole_library_sha256=hashlib.sha256(binary).hexdigest(),
                        fatbin_sha256=hashlib.sha256(fat).hexdigest(),
                        gpu_text_bytes=len(text), gpu_text_sha256=hashlib.sha256(text).hexdigest(),
                        gpu_rodata_bytes=len(descriptors), gpu_rodata_sha256=hashlib.sha256(descriptors).hexdigest(),
                        gpu_elf_flags=struct.unpack_from("<I", image, 48)[0]))
    images.append((text, descriptors))
report = dict(records=records, gpu_machine_code_identical=images[0][0] == images[1][0],
              gpu_descriptors_and_constants_identical=images[0][1] == images[1][1],
              scope="Exact device section bytes, not an independent numerical test or proof of host dispatch/fallback correctness.")
with (ROOT / "REGISTER-A2-DEVICE-CODE-COMPARISON.json").open("x") as stream:
    json.dump(report, stream, indent=2)
print(json.dumps(report), flush=True)
if not report["gpu_machine_code_identical"] or not report["gpu_descriptors_and_constants_identical"]:
    raise RuntimeError("Device code changed; do not reuse A1 arithmetic qualification without investigation")
