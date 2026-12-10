; Offline check of the SM120 QMD path in host_device.asm: no GPU. Builds graphs
; into plain memory with stubbed submission and checks the v05 fields a wrong
; offset would break. Exits with the number of the first failed check.
bits 64
default rel
%ifndef SASS_SM120
%error "test_qmd5 checks v05 QMDs: build with SASS_DEFINES=-DSASS_SM120"
%endif
%include "nvrm_consts.inc"
extern gpu_fill_qmd_base
global _start
%define SLOT(n) (pool+(n)*1024)
section .bss
alignb 4096
pool: resb 8192
control: resb 16384
snapshot: resb 8192
position: resq 1
data_bytes: resq 1
data_base: resq 1
section .rodata
alignb 256
sass_begin: times 256 db 0
sass_end:
section .text
%include "host_device.asm"
; Stubs for what the real graph runtime provides.
gpu_init:
gpu_alloc:
gpu_dma_copy:
build_decode_graph:
fatal:
bad_shape:
    mov edi,99
    jmp quit
gpu_submit_compute:
gpu_wait_u64:
    ret
quit:
    mov eax,60
    syscall

%assign check_no 0
%macro CHECK 3                  ; size, actual memory, expected register or imm
    %assign check_no check_no+1
    mov edi,check_no
    cmp %1 %2,%3
    jne quit
%endmacro
%macro BUILD3 0
    mov qword [target_pool],pool
    mov dword [k_regs],40
    mov dword [grid_y],7
    mov qword [args],0x11223344
    mov qword [args+31*8],0x55667788
%assign i 1
%rep 3
    mov edi,sass_begin
    mov esi,i*100
    call launch_ex
%assign i i+1
%endrep
%endmacro
; Fields common to every slot of a three-QMD graph. %1 = slot.
%macro CHECK_SLOT 1
    mov eax,[SLOT(%1)+468/8]
    shr eax,468&7
    and eax,15
    CHECK dword,eax,5                           ; QMD_MAJOR_VERSION
    CHECK dword,[SLOT(%1)+1248/8],(%1+1)*100    ; GRID_WIDTH
    CHECK word,[SLOT(%1)+1280/8],7              ; GRID_HEIGHT
    movzx eax,word [SLOT(%1)+1128/8]
    and eax,0x1ff
    CHECK dword,eax,42                          ; REGISTER_COUNT + 2
    mov rax,[SLOT(%1)+1344/8]
    mov rcx,(1<<49)-1
    and rax,rcx
    shl rax,6
    CHECK qword,rax,SLOT(%1)+0x180              ; CONSTANT_BUFFER_ADDR
    mov rax,[SLOT(%1)+1395/8]
    shr rax,1395&7
    and eax,0x1fff
    CHECK dword,eax,(1024-0x180-32)/16          ; CONSTANT_BUFFER_SIZE_SHIFTED4
    CHECK qword,[SLOT(%1)+0x180+0x160],0x11223344
    CHECK qword,[SLOT(%1)+0x180+0x160+31*8],0x55667788
    mov rax,GPU_SHARED_MEM_WINDOW
    CHECK qword,[SLOT(%1)+0x180+0x18],rax
%endmacro
; %1 = slot, %2 = linked to the next slot, %3 = release enabled
%macro CHECK_LINK 3
    mov eax,[SLOT(%1)+336/8]
    and eax,1
    CHECK dword,eax,%2                          ; DEPENDENT_QMD0_ENABLE
%if %2
    mov eax,SLOT(%1+1)
    shr eax,8
    CHECK dword,[SLOT(%1)+384/8],eax            ; DEPENDENT_QMD0_POINTER
%endif
    mov eax,[SLOT(%1)+288/8]
    and eax,1
    CHECK dword,eax,%3                          ; RELEASE0_ENABLE
%if %3
    mov eax,[SLOT(%1)+480/8]
    CHECK dword,eax,control+0x2000              ; RELEASE0_ADDR
    mov rax,[sequence]
    CHECK qword,[SLOT(%1)+544/8],rax            ; RELEASE0_PAYLOAD
%endif
%endmacro
; Compare pool with snapshot except the release payload of the last slot.
%macro CHECK_SNAPSHOT 0
    mov rax,[snapshot+2*1024+QMD_PAYLOAD]
    mov [SLOT(2)+QMD_PAYLOAD],rax
    mov esi,pool
    mov edi,snapshot
    mov ecx,3*1024/8
    repe cmpsq
    setne al
    CHECK byte,al,0
%endmacro

align 16
_start:
    mov qword [ctrl],control
    mov qword [qmd_pool],pool
    mov qword [dec_pool],pool
    mov qword [program],pool
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rax,0x123456789
    mov [sequence],rax
; Dynamic graph.
    BUILD3
    call flush_graph
%assign n 0
%rep 3
    CHECK_SLOT n
%assign n n+1
%endrep
    CHECK_LINK 0,1,0
    CHECK_LINK 1,1,0
    CHECK_LINK 2,0,1
; Persistent decode graph: two forward QMDs, one head QMD.
    BUILD3
    mov qword [dec_fwd_cnt],2
    call bake_decode_pool
    mov edi,1
    call run_decode_pool
    CHECK_LINK 0,1,0
    CHECK_LINK 1,1,0
    CHECK_LINK 2,0,1
    mov esi,pool
    mov edi,snapshot
    mov ecx,3*1024/8
    rep movsq
    xor edi,edi
    call run_decode_pool                        ; forward only
    CHECK_LINK 1,0,1
    CHECK_SLOT 1
    mov edi,1
    call run_decode_pool                        ; relinked
    CHECK_LINK 1,1,0
    CHECK_LINK 2,0,1
    CHECK_SNAPSHOT
; Static graph.
    BUILD3
    mov edi,pool
    call bake_static_pool
    mov edi,99
    cmp rax,3
    jne quit
    mov edi,pool
    mov esi,3
    call run_static_pool
    CHECK_SLOT 2
    CHECK_LINK 1,1,0
    CHECK_LINK 2,0,1
    xor edi,edi
    jmp quit
