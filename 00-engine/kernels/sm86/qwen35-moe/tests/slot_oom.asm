; Drive the real slot loop and block allocator with two physical blocks.
%define Q4_BLOCKS
%define Q4_POOL_BLOCKS 2
%define SERVE_REPLAY
%define QKV 24
%include "tests/slot_http.asm"
%include "kv_blocks.inc"

section .data
nlayer: dq 1
kvwidth: dq 512
kv_half: db 1
mtp_ready: db 0
q4_has_indexer: db 0
remaining: dd 2
section .bss
layers: resb 320
tables: resb 2*4096

section .text
global oom_start
oom_start:
    mov qword [kv_table],tables
    mov qword [kv_table+8],tables+4096
    mov qword [kv_plane],256*512*2
    mov qword [kv_bytes_block],256*512*4
    jmp _start

gpu_alloc:
    xor eax,eax
    cmp dword [remaining],0
    je fail_gpu                     ; no growth after startup
    mov eax,[remaining]
    dec dword [remaining]
    shl eax,20
.done:
    ret
