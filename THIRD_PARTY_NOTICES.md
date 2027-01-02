# Third-Party Notices

Kiln is licensed under the [MIT License](LICENSE). It bundles the third-party components below, each under its own license.

| Component | Files | License | Reaches your binary? |
| --- | --- | --- | --- |
| [Clay](#clay) v0.14, altered | `deps/clay.h`, compiled by `deps/clay_impl.c` | zlib/libpng | Yes, with the `kiln` module |
| [stb_truetype](#stb_truetype) v1.28 | `deps/stb_truetype.h`, compiled by `deps/stb_truetype_impl.c` | MIT or public domain | No, host font baker only |
| [Plus Jakarta Sans](#fonts) v2.071 | `assets/fonts/PlusJakartaSans-{Regular,Bold}.ttf` | SIL OFL 1.1 | Only if you bake or embed it |
| [JetBrains Mono](#fonts) v2.211 | `assets/fonts/JetBrainsMono-Medium.ttf` | SIL OFL 1.1 | Only if you bake or embed it |

`kiln-core` and `kiln-behaviors` contain none of these components. SDL3, EGL, GLES, and OpenGL are linked from the system and are not bundled.

## Clay

- **Upstream:** <https://github.com/nicbarker/clay>, tag `v0.14`
- **Copyright:** Copyright (c) 2024 Nic Barker
- **License:** zlib/libpng

[deps/clay.h](deps/clay.h) is an **altered source version**, not the original software. Its header marks it as such. Kiln's changes:

- Raises the `scrollContainerDatas` cap from 10 to 64, retires records left undeclared by the previous layout, and skips inserting beyond capacity so >64 sibling clip containers do not trigger an internal error.
- Guards blank lines against an out-of-bounds read during text wrapping.
- Always emits balanced `SCISSOR_START` / `SCISSOR_END` commands.
- Preserves the inherited scissor box and axes on floating roots, applies single-axis clip checks in `Clay_SetPointerState`, and records each element's root clip ID and tree root index for hit testing and privacy bounds.
- Reports element and ID table overflow, compacts stale IDs before the persistent table fills across frames, skips configuration of dropped elements, and clears the ID table or text measurement cache after it overflows.
- Applies an explicit `childOffset` even when no scroll record exists.
- Makes `Clay__currentContext` thread-local.
- Backports upstream [`3ccfa0f`](https://github.com/nicbarker/clay/commit/3ccfa0f): clip containers exclude `childGap` from their minimum size.
- Backports upstream [`d9d0b6c`](https://github.com/nicbarker/clay/commit/d9d0b6c): floating elements honor `PERCENT` sizing.

[deps/clay_impl.c](deps/clay_impl.c) is Kiln's own code (MIT). It compiles `clay.h` and adds Kiln's C entry points, including per-context overflow checks and a shared walk of up to 64 clip ancestors for bounds and hit testing.

```text
zlib/libpng license

Copyright (c) 2024 Nic Barker

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the
use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

    1. The origin of this software must not be misrepresented; you must not
    claim that you wrote the original software. If you use this software in a
    product, an acknowledgment in the product documentation would be
    appreciated but is not required.

    2. Altered source versions must be plainly marked as such, and must not
    be misrepresented as being the original software.

    3. This notice may not be removed or altered from any source
    distribution.
```

## stb_truetype

- **Upstream:** <https://github.com/nothings/stb>, `stb_truetype.h` v1.28
- **Author:** Sean Barrett / RAD Game Tools; additional contributors are listed in the header
- **License:** your choice of MIT or public domain (Unlicense)
- **Kiln changes:** none

[deps/stb_truetype.h](deps/stb_truetype.h) is compiled only into the host build tool `kiln-bake-atlas`. It is never linked into target runtimes. [deps/stb_truetype_impl.c](deps/stb_truetype_impl.c) is Kiln's own wrapper (MIT).

```text
------------------------------------------------------------------------------
This software is available under 2 licenses -- choose whichever you prefer.
------------------------------------------------------------------------------
ALTERNATIVE A - MIT License
Copyright (c) 2017 Sean Barrett
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
------------------------------------------------------------------------------
ALTERNATIVE B - Public Domain (www.unlicense.org)
This is free and unencumbered software released into the public domain.
Anyone is free to copy, modify, publish, use, compile, sell, or distribute this
software, either in source code form or as a compiled binary, for any purpose,
commercial or non-commercial, and by any means.
In jurisdictions that recognize copyright laws, the author or authors of this
software dedicate any and all copyright interest in the software to the public
domain. We make this dedication for the benefit of the public at large and to
the detriment of our heirs and successors. We intend this dedication to be an
overt act of relinquishment in perpetuity of all present and future rights to
this software under copyright law.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
------------------------------------------------------------------------------
```

## Fonts

- **Plus Jakarta Sans:** Copyright 2020 The Plus Jakarta Sans Project Authors (<https://github.com/tokotype/PlusJakartaSans>)
- **JetBrains Mono:** Copyright 2020 The JetBrains Mono Project Authors (<https://github.com/JetBrains/JetBrainsMono>). JetBrains Mono is a trademark of JetBrains s.r.o.
- **License:** SIL Open Font License 1.1, no Reserved Font Name declared

Kiln's demos, examples, and tests use these fonts. If you embed one, or a `KLA1` atlas baked from one, ship its copyright notice and license with your app. The text below is also in [assets/fonts/OFL.txt](assets/fonts/OFL.txt).

```text
Copyright 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono)
Copyright 2020 The Plus Jakarta Sans Project Authors (https://github.com/tokotype/PlusJakartaSans)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
https://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```
