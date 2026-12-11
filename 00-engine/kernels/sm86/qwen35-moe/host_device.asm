; Decode attention switches to split-K stripes at this position.
%define STRIPE_POSITION 512
; Slot layout: QMD at +0, cbuf0 after it, kernel arguments at cbuf0 + 0x160.
; Blackwell takes 384-byte v05 QMDs, so cbuf0 moves up to 0x200 and keeps room
; for 20 argument qwords; kernels read 16. At 0x180, not 256-byte aligned, every
; launch costs about 0.2 us more. The QMDs are built as v03 in qmd_host and converted
; in place just before upload.
QMD_SLOT equ 1024
%ifdef SASS_SM120
QMD_CBUF equ 0x200
QMD_ARGS equ 20
QMD_CBUF_SIZE4 equ (0x160+QMD_ARGS*8)/16
QMD_PAYLOAD equ 544/8
extern gpu_qmd_to_v5
%else
QMD_CBUF equ 0x100
QMD_ARGS equ 32
QMD_CBUF_SIZE4 equ 0x30
QMD_PAYLOAD equ 104
%endif
section .rodata
bad_gpu: db 'GPU selection, initialization or VRAM allocation failed',10,0
section .bss
ctrl: resq 1
qmd_pool: resq 1
dec_pool: resq 1
sequence: resq 1
pending: resq 1
dec_long: resb 1
dec_ready: resb 1
dec_linked: resb 1
dec_inv_all: resb 1
alignb 8
dec_fwd_cnt: resq 1
dec_tot_cnt: resq 1
alignb 64
qmd_host: resb 4096*1024
%ifdef SASS_SM120
; Last forward QMD of the decode graph: linked to the head, or ending the graph.
dec_v03: resb QMD_SIZE
dec_linked_v5: resb 384
dec_alone_v5: resb 384
%endif
program: resq 1
stage: resq 1
weights: resq 1
args: resq 32
grid_y: resd 1
grid_z: resd 1
k_block_x: resd 1
k_regs: resd 1
k_shmem: resd 1
k_smem_cfg: resd 1
k_prefetch: resd 1
section .text
; gpu_init already ranks NVRM CARD_INFO entries by PCI domain/bus/device/function.
device_init:
    call gpu_init
    test rax,rax
    js fail_gpu
    mov edi,1048576
    mov esi,1|2|8
    call alloc_checked
    mov [ctrl],rax
    mov edi,4<<20
    mov esi,2|8|16                   ; BAR-mapped VRAM for dynamic/prefill QMDs
    call alloc_checked
    mov [qmd_pool],rax
    mov edi,2<<20
    mov esi,2|8|16                   ; BAR-mapped VRAM for persistent decode QMD graph
    call alloc_checked
    mov [dec_pool],rax
    mov edi,sass_end
    sub edi,sass_begin
    add edi,4096
    mov esi,2|16
    call alloc_checked
    mov [program],rax
    mov rdi,rax
    mov esi,sass_begin
    mov ecx,sass_end
    sub ecx,esi
    rep movsb
    sfence
    mov edi,16<<20
    mov esi,2|16                     ; 16 MiB BAR window, then VRAM-to-VRAM DMA
    call alloc_checked
    mov [stage],rax
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov r12,rax
    mov r13,[data_base]
    mov r14,[data_bytes]
.upload:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .upload
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov byte [dec_ready],0
    mov byte [dec_linked],0
    ret
; Copy to a CPU-visible GPU mapping. Non-temporal stores coalesce the
; write-combined PCIe transactions for both weights and QMDs.
stream_to_gpu:
    mov rcx,rdx
    shr rcx,6
    jz .tail
.stream:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .stream
.tail:
    mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret
alloc_checked:
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    ret
fail_gpu:
    lea rdi,[bad_gpu]
    jmp fatal

; Legacy 32-thread launch wrapper (used by fallback kernels).
launch:
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
; Configurable launch: EDI = linked SASS symbol, ESI = grid_x.
; Caller fills args, grid_y, grid_z, k_block_x, k_regs, k_shmem, k_smem_cfg, k_prefetch.
; Targets [qmd_pool] unless building persistent decode graph ([build_target_pool]).
launch_ex:
%ifdef PROFILE_QMD
    mov rax,[pending]
    cmp eax,4096
    jae bad_shape
    mov edx,edi
    or edx,[profile_group]
    mov [profile_ids+rax*4],edx
%endif
    push rbx
    push rsi
    sub edi,sass_begin
    mov rsi,[program]
    add rsi,rdi
    mov ebx,[pending]
    cmp ebx,4096
    jae bad_shape
    shl ebx,10
    add rbx,qmd_host
    mov rdi,rbx
    mov edx,[k_prefetch]
    lea rcx,[rbx+QMD_CBUF]
    mov r8d,[k_regs]
    mov r9d,[k_shmem]
    call gpu_fill_qmd_base
    ; Override smem_cfg if != 9 (e.g., 17 = 64KB SMEM for HMMA prefill)
    mov eax,[k_smem_cfg]
    cmp eax,9
    je .cfg_ok
    mov ecx,[rbx+17*4]
    and ecx,~(0x3f<<18)
    mov edx,eax
    shl edx,18
    or ecx,edx
    mov [rbx+17*4],ecx
    mov ecx,[rbx+20*4]
    and ecx,~(0x3f<<17)
    shl eax,17
    or ecx,eax
    mov [rbx+20*4],ecx
.cfg_ok:
    mov rax,rbx
    sub rax,qmd_host
    add rax,[target_pool]
    cmp qword [pending],0
    je .root
    mov rdx,rax
    shr rdx,8
    mov [rbx-1024+QMD_DEP0_PTR_OFF],edx
    or dword [rbx-1024+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
.root:
    add rax,QMD_CBUF
    mov [rbx+32*4],eax
    shr rax,32
    or eax,(QMD_CBUF_SIZE4<<19)
    mov rdx,[target_pool]
    cmp rdx,[qmd_pool]
    jne .cbuf_noinv
    or eax,(1<<18)
.cbuf_noinv:
    mov [rbx+33*4],eax
    pop rax
    mov [rbx+48],eax
    mov eax,[grid_y]
    mov [rbx+52],eax
    mov eax,[grid_z]
    mov [rbx+56],eax
    mov ax,[k_block_x]
    mov [rbx+74],ax
    lea rdi,[rbx+QMD_CBUF+0x160]
    lea rsi,[args]
    mov ecx,QMD_ARGS
    rep movsq
    inc qword [pending]
    pop rbx
    ret

section .bss
target_pool: resq 1
section .text

; Submit pushbuffer pointing to RDI = root QMD VRAM VA and wait for [sequence].
submit_and_wait:
    push rbx
    mov rbx,rdi
    mov rdi,[ctrl]
    add rdi,0x1000
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov dword [rdi+4],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rbx
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    pop rbx
    ret

%ifdef SASS_SM120
; Convert the [pending] QMDs in qmd_host from v03 to v05, in place. Slots do not
; move, so the dependency pointers stay valid.
qmds_to_v5:
    push rbx
    push r12
    mov r12,[pending]
    mov ebx,qmd_host
.next:
    mov rdi,rbx
    mov rsi,rbx
    xor edx,edx
    call gpu_qmd_to_v5
    add rbx,QMD_SLOT
    dec r12
    jnz .next
    pop r12
    pop rbx
    ret
; The end of the decode forward pass toggles between two states; build both.
bake_decode_v5:
    push rbx
    mov rbx,[dec_fwd_cnt]
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov rsi,rbx
    mov edi,dec_v03
    mov ecx,QMD_SIZE/8
    rep movsq
    and dword [dec_v03+QMD_DEP0_CTRL_OFF],~QMD_DEP0_LINK
    mov dword [dec_v03+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [dec_v03+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [dec_v03+100],eax
    mov edi,dec_v03
    mov esi,dec_alone_v5
    xor edx,edx
    call gpu_qmd_to_v5
    call qmds_to_v5
    mov rsi,rbx
    mov edi,dec_linked_v5
    mov ecx,384/8
    rep movsq
    pop rbx
    ret
%endif

; Submit a complete linked dynamic device graph from qmd_host -> qmd_pool.
flush_graph:
    push rbx
    mov rbx,[pending]
    test rbx,rbx
    jz .done
%ifdef PROFILE_QMD
    call profile_prepare
%endif
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    inc qword [sequence]
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov rax,[sequence]
    mov [rbx+104],rax
%ifdef SASS_SM120
    call qmds_to_v5
%endif
    mov rdx,[pending]
    shl rdx,10
    mov rdi,[qmd_pool]
    mov esi,qmd_host
    call stream_to_gpu
    mov qword [pending],0
    mov rdi,[qmd_pool]
    call submit_and_wait
%ifdef PROFILE_QMD
    call profile_dump
%endif
.done:
    pop rbx
    ret

; Finalize & upload the pre-baked persistent decode QMD graph once into dec_pool.
; Expects [pending] = dec_tot_cnt and [dec_fwd_cnt] already recorded.
; Linked end-to-end by default (dec_linked = 1); slot (dec_fwd_cnt-1) has REL0_EN=0.
bake_decode_pool:
    push rbx
    mov rax,[pending]
    mov [dec_tot_cnt],rax
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov qword [rbx+104],0
%ifdef SASS_SM120
    call bake_decode_v5
%endif
    ; Upload entire decode graph to BAR-mapped VRAM ONCE!
    mov rdx,[dec_tot_cnt]
    shl rdx,10
    mov rdi,[dec_pool]
    mov esi,qmd_host
    call stream_to_gpu
    mov qword [pending],0
    mov byte [dec_ready],1
    mov byte [dec_linked],1
    mov byte [dec_inv_all],1
    pop rbx
    ret

; Execute pre-baked persistent decode graph in ONE BAR0 doorbell ring!
; EDI = run_head (1 = full forward+head+argmax, 0 = forward only).
run_decode_pool:
    push rbx
    push r12
    mov r12d,edi
    cmp qword [position],STRIPE_POSITION
    setae al
    cmp al,[dec_long]
    je .geometry_ready
    call build_decode_graph
.geometry_ready:
    inc qword [sequence]
    mov rbx,[dec_fwd_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    test r12d,r12d
    jz .fwd_only
    ; Full forward + head + argmax
    cmp byte [dec_linked],1
    je .patch_tot_seq
    ; Relink dec_fwd_cnt-1 -> dec_fwd_cnt and disable its release0 (DW25=0!)
%ifdef SASS_SM120
    mov rdi,rbx
    mov esi,dec_linked_v5
    mov ecx,384/8
    rep movsq
%else
    mov dword [rbx+100],0
    mov dword [rbx+44],QMD_DW11_FLAGS
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    or eax,QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
%endif
    mov byte [dec_linked],1
.patch_tot_seq:
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    mov rax,[sequence]
    mov [rbx+QMD_PAYLOAD],rax
    sfence
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r12
    pop rbx
    ret
.fwd_only:
    ; Forward only: unlink dec_fwd_cnt-1 and enable its release0 (DW24..27!)
    cmp byte [dec_linked],0
    je .patch_fwd_seq
%ifdef SASS_SM120
    mov rdi,rbx
    mov esi,dec_alone_v5
    mov ecx,384/8
    rep movsq
%else
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    and eax,~QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
%endif
    mov byte [dec_linked],0
.patch_fwd_seq:
    mov rax,[sequence]
    mov [rbx+QMD_PAYLOAD],rax
    sfence
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r12
    pop rbx
    ret

; Bake pending QMDs in qmd_host into static BAR-mapped pool RDI. Returns RAX = QMD count.
bake_static_pool:
    push rbx
    push r12
    mov r12,rdi
    mov rax,[pending]
    mov rbx,rax
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rcx,[ctrl]
    add rcx,0x2000
    mov [rbx+96],ecx
    shr rcx,32
    or ecx,QMD_REL0_FLAGS_64B
    mov [rbx+100],ecx
    mov qword [rbx+104],0
%ifdef SASS_SM120
    call qmds_to_v5
    mov rax,[pending]
%endif
    mov rdx,rax
    shl rdx,10
    mov rdi,r12
    mov esi,qmd_host
    push rax
    call stream_to_gpu
    pop rax
    mov qword [pending],0
    mov byte [dec_inv_all],1
    pop r12
    pop rbx
    ret

; Execute static BAR-mapped pool RDI with QMD count RSI in ONE BAR0 doorbell ring!
run_static_pool:
    push rbx
    inc qword [sequence]
    lea rbx,[rsi-1]
    shl rbx,10
    add rbx,rdi
    mov rax,[sequence]
    mov [rbx+QMD_PAYLOAD],rax
    sfence
    call submit_decode_and_wait
    pop rbx
    ret

; Fast pushbuffer submit for persistent decode pool (INV_GLOBAL_DATA + INV_SKED)
submit_decode_and_wait:
    push rbx
    mov rbx,rdi
    mov rdi,[ctrl]
    add rdi,0x1000
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov eax,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp byte [dec_inv_all],0
    je .inv_ok
    mov byte [dec_inv_all],0
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
.inv_ok:
    mov [rdi+4],eax
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rbx
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    pop rbx
    ret

%ifdef PROFILE_QMD
section .bss
profile_group: resd 1
profile_ids: resd 4096
profile_count: resq 1
section .text
; REL0 format 4 writes a 32-bit payload and the 64-bit GPU end timestamp.
; Append a marker to carry the normal completion semaphore.
profile_prepare:
%ifdef PROFILE_SINGLE
    cmp dword [profile_ids],k_profile_marker
    jne .skip
%else
    cmp qword [batch],1
    jbe .skip
%endif
    mov [profile_count],rbx
    mov edi,k_profile_marker
    mov esi,1
    call launch
    mov rdx,[ctrl]
    add rdx,0x10000
    mov rdi,qmd_host
    xor ecx,ecx
.stamp:
    mov rax,rdx
    mov [rdi+96],eax
    shr rax,32
    or eax,0x00880000
    mov [rdi+100],eax
    mov eax,[profile_ids+rcx*4]
    mov [rdi+104],eax
    add rdx,16
    add rdi,1024
    inc ecx
    cmp rcx,rbx
    jb .stamp
    inc rbx
.skip:
    ret
profile_dump:
    mov rdx,[profile_count]
    test rdx,rdx
    jz .done
    shl rdx,4
    mov edi,2
    mov rsi,[ctrl]
    add rsi,0x10000
    call sys_write_all
    mov qword [profile_count],0
.done:
    ret
%endif
