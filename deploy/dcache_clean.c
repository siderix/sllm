// SPDX-License-Identifier: GPL-3.0-or-later
// Clean and invalidate data-cache lines to the point of coherency, so the fabric's
// non-coherent PS HP ports read what the CPU wrote into huge-page weight buffers.
void dcache_clean_poc(char *p, unsigned long n) {
    for (char *e = p + n; p < e; p += 64) __asm__ volatile("dc civac, %0" ::"r"(p) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}
