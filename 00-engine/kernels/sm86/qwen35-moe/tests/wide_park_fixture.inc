; Test-only backpressure at the boundary of the real scheduler.
; A 1-QMD capacity leaves the submitted plans usable but forces
; every new bake to take the private path.
section .rodata
pair_sets: dd 0x8092,0xaaaa,0x4114,0xffff
section .bss
pair_steps: resd 1
pair_test: resd 1
alignb 1024
test_park: resb HOST_QMDS*1024
    resb ATTN_TABLE_BYTES
section .text
extern __real_sb_plan
global __wrap_sb_plan
__wrap_sb_plan:
    cmp dword [pair_test],23
    jb __real_sb_plan
    inc dword [pair_steps]
    mov eax,[slot_req+4]
    test eax,4
    jz .capacity
    mov qword [wide_limit],1
.capacity:
    test eax,8
    jz .cursor
    mov dword [rdi+arena.cursor],0
.cursor:
    and eax,3
    mov eax,[pair_sets+rax*4]
    mov r9,[rdi+arena.rows]
    mov r10d,[rdi+arena.slots]
.row:
    shr eax,1
    setc byte [r9+seq.active]
    add r9,seq_size
    dec r10d
    jnz .row
    jmp __real_sb_plan
