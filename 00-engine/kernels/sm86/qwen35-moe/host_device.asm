%define NORMAL_QMDS 8192
%ifdef Q4_BATCH_WIDE
%ifdef GSQ_MMQ
    %fatal "Q4_BATCH_WIDE does not support GSQ_MMQ"
%endif
%ifdef Q4_BLOCKS
    %fatal "Q4_BATCH_WIDE requires contiguous KV; omit Q4_BLOCKS"
%endif
%define ATTN_TABLE_BYTES (64*1024)
%ifndef Q4_MIXED
    %fatal "Q4_BATCH_WIDE requires Q4_MIXED"
%endif
%ifdef Q4_SLOT_ASYNC
    %fatal "Q4_BATCH_WIDE requires synchronous submission; omit Q4_SLOT_ASYNC"
%endif
%ifdef SASS_SM120
    %fatal "Q4_BATCH_WIDE requires SM86 or SM89"
%endif
%ifdef Q4_BATCH_HEAD
    %fatal "Q4_BATCH_WIDE replaces Q4_BATCH_HEAD"
%endif
%include "slot_limit.inc"
%define WIDE_FIXED_QMDS 2048
%define WIDE_ROW_QMDS 512
%define HOST_QMDS (WIDE_FIXED_QMDS+WIDE_ROW_QMDS*SLOT_MAX)
%if HOST_QMDS < NORMAL_QMDS
    %define HOST_QMDS NORMAL_QMDS
%endif
%else
%ifdef Q4_BATCH_HEAD
%ifndef Q4_MIXED
    %error Q4_BATCH_HEAD requires Q4_MIXED
%endif
%ifdef SASS_SM120
    %error Q4_BATCH_HEAD requires SM86 or SM89
%endif
%endif
%define HOST_QMDS NORMAL_QMDS
%endif

section .rodata
%ifdef QWEN4_GSQ
align 16
iq_tables: incbin "iq.bin"
iq_bytes equ $-iq_tables
%ifdef GSQ_MMQ
%if iq_bytes != 37504
%error "MMQ codebook layout mismatch"
%endif
%elif iq_bytes != 33920
%error "IQ codebook layout mismatch"
%endif
section .bss
alignb 8
iq_va: resq 1
gsq_emb_host: resq 1
gsq_emb_wc: resq 1
gsq_trunk_end: resq 1
section .rodata
%endif
bad_gpu: db 'GPU selection, initialization or VRAM allocation failed',10,0
bad_seq_head: db 'VRAM allocation failed: the attention cache for --max-seq ',0
bad_seq_mid: db ' does not fit in free GPU memory. Try --max-seq ',0
bad_seq_tail: db ' or lower.',10,0
section .bss
ctrl: resq 1
qmd_pool: resq 1
%define DECODE_QMDS 2048
dec_pool: resq 1
sequence: resq 1
pending: resq 1
dec_long: resb 1
dec_sparse: resb 1
dec_ready: resb 1
dec_linked: resb 1
dec_inv_all: resb 1
alignb 8
dec_fwd_cnt: resq 1
dec_tot_cnt: resq 1
alignb 64
qmd_host: resb HOST_QMDS*1024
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
%ifdef SASS_SM120
; Blackwell (0xCEC0) runs QMD v05_00 (384 B). The pools keep the v03 QMDs and
; their cbuf0 at a 1024 B stride, and each pool has a v05 shadow pool at the
; same stride: shadow slot = pool slot + delta. Every upload or patch of a v03
; slot rewrites its shadow (gpu_qmd_to_v5), and submits launch the shadow root.
; Each shadow QMD's cbuf0 still points at its v03 slot.
%define QMD5_MAX_POOLS 3
qmd5_pools: resq 3*QMD5_MAX_POOLS      ; base, end, shadow - base
qmd5_npools: resq 1
alignb 64
dec_last_fwd_v3: resb 256              ; host mirror of dec_pool[dec_fwd_cnt-1] (avoids BAR readback)
dec_last_tot_v3: resb 256              ; host mirror of dec_pool[dec_tot_cnt-1] (avoids BAR readback)
%endif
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
    mov edi,NORMAL_QMDS*1024
    mov esi,2|8|16                   ; BAR-mapped VRAM for dynamic/prefill QMDs
    call alloc_checked
    mov [qmd_pool],rax
%ifdef SASS_SM120
    mov rdi,rax
    mov esi,NORMAL_QMDS*1024
    call qmd5_shadow_alloc
%endif
    mov edi,DECODE_QMDS*1024
    mov esi,2|8|16                   ; BAR-mapped VRAM for persistent decode QMD graph
    call alloc_checked
    mov [dec_pool],rax
%ifdef SASS_SM120
    mov rdi,rax
    mov esi,DECODE_QMDS*1024
    call qmd5_shadow_alloc
%endif
    mov edi,sass_end
    sub edi,sass_begin
%ifdef QWEN4_GSQ
    add edi,iq_bytes
%endif
    add edi,4096
    mov esi,2|16
    call alloc_checked
    mov [program],rax
    mov rdi,rax
    mov esi,sass_begin
    mov ecx,sass_end
    sub ecx,esi
    rep movsb
%ifdef QWEN4_GSQ
    mov [iq_va],rdi
    mov esi,iq_tables
    mov ecx,iq_bytes
    rep movsb
%endif
    sfence
    mov edi,16<<20
    mov esi,2|16                     ; 16 MiB BAR window, then VRAM-to-VRAM DMA
    call alloc_checked
    mov [stage],rax
%ifdef QWEN4_GSQ
    call gsq_upload_plan
    cmp qword [gsq_emb_host],0
    je .whole
    ; Only the four output tensors precede the token table. Bias the
    ; device base so every trunk descriptor (including slices) keeps
    ; its original GGUF offset. Copy the two live ranges, not the gap.
    mov rax,[embed]
    mov rdi,[gsq_trunk_end]
    sub rdi,[rax+tensor.bytes]
    xor esi,esi
    call alloc_checked
    mov r12,rax
    mov rcx,[embed]
    sub rax,[rcx+tensor.bytes]
    mov [weights],rax
    mov r13,[data_base]
    mov r14,[rcx+tensor.offset]
    call .copy
    mov rcx,[embed]
    add r13,[rcx+tensor.bytes]
    mov r14,[gsq_trunk_end]
    sub r14,[rcx+tensor.offset]
    sub r14,[rcx+tensor.bytes]
    jmp .last
.whole:
%endif
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov r12,rax
    mov r13,[data_base]
    mov r14,[data_bytes]
.last:
    call .copy
    jmp .ready
.copy:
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
    ret
.ready:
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
%ifdef QWEN4_GSQ
; The regular descriptors are also used by CPU probes. Leave them alone
; for unpaired shards and layouts other than output | BF16 embed | trunk.
gsq_upload_plan:
    cmp byte [gsq_iq],0
    je .done
    cmp qword [ple_table_base],0
    je .done
    cmp qword [nlayer],40
    jne .done
    cmp qword [dim],2048
    jne .done
    cmp byte [mtp_disabled],0
    je .done
    mov r8,[embed]
    cmp dword [r8+tensor.type],30
    jne .done
    cmp qword [r8+tensor.row],4096
    jne .done
    mov r9,[r8+tensor.offset]
    test r9,63
    jnz .done
    mov r10,[r8+tensor.bytes]
    add r10,r9
    mov r11,r10
    mov rcx,[tensor_count]
    lea rdi,[tensor_index]
.scan:
    cmp rdi,r8
    je .next
    mov rax,[rdi+tensor.offset]
    mov rdx,[rdi+tensor.bytes]
    add rdx,rax
    cmp rdi,[lm_head]
    je .prefix
    cmp rdi,[out_hc_norm]
    je .prefix
    cmp rdi,[out_hc_down]
    je .prefix
    cmp rdi,[out_hc_up]
    je .prefix
    cmp rax,r10
    jb .done
    mov rsi,[rdi+tensor.name]
    cmp qword [rsi],7
    jb .live
    cmp dword [rsi+8],'blk.'
    jne .live
    cmp word [rsi+12],'40'
    jne .live
    cmp byte [rsi+14],'.'
    jne .live
    cmp dword [rdi+tensor.type],8   ; prepare_imma_weights still scans Q8
    jne .next
.live:
    cmp rdx,r11
    cmova r11,rdx
    jmp .next
.prefix:
    cmp rdx,r9
    ja .done
.next:
    add rdi,tensor_size
    dec rcx
    jnz .scan
    cmp r11,r10
    jbe .done
    cmp r8,[lm_head]               ; no tied output
    je .done
    mov [gsq_trunk_end],r11
    add r9,[data_base]
    mov [gsq_emb_host],r9
    mov rdx,[r8+tensor.bytes]
    %macro BIAS_HEAD 1
        mov rax,[%1]
        add [rax+tensor.offset],rdx
    %endmacro
    BIAS_HEAD lm_head
    BIAS_HEAD out_hc_norm
    BIAS_HEAD out_hc_down
    BIAS_HEAD out_hc_up
    %unmacro BIAS_HEAD 1
.done:
    ret
%endif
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

%ifdef SASS_SM120
; qmd5_shadow_alloc(rdi = pool base, esi = pool bytes): allocate the pool's v05
; shadow (same size and mapping) and register base, end and delta.
qmd5_shadow_alloc:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    mov rbx,[qmd5_npools]
    cmp rbx,QMD5_MAX_POOLS
    jae fail_gpu
    mov edi,r13d
    mov esi,2|8|16
    call alloc_checked
    lea rcx,[rbx+rbx*2]
    lea rdx,[qmd5_pools]
    lea rcx,[rdx+rcx*8]
    mov [rcx],r12
    lea rdx,[r12+r13]
    mov [rcx+8],rdx
    sub rax,r12
    mov [rcx+16],rax
    inc qword [qmd5_npools]
    pop r13
    pop r12
    pop rbx
    ret

; qmd5_delta(rdi = VA in a registered pool) -> rax = shadow - pool.
; Preserves every register but rax.
qmd5_delta:
    push rcx
    push rdx
    lea rdx,[qmd5_pools]
    mov rcx,[qmd5_npools]
.find:
    test rcx,rcx
    jz fail_gpu
    cmp rdi,[rdx]
    jb .next
    cmp rdi,[rdx+8]
    jae .next
    mov rax,[rdx+16]
    pop rdx
    pop rcx
    ret
.next:
    add rdx,24
    dec rcx
    jmp .find

; qmd5_sync(rdi = v03 source, rsi = pool slot VA it belongs at, edx = QMD count):
; write the v05 shadow of each 1024 B slot. The source is qmd_host or the pool.
; Preserves rbx, rbp, r12-r15.
qmd5_sync:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    mov rdi,r13
    call qmd5_delta
    mov r15,rax
    test r14d,r14d
    jz .done
.lp:
    mov rdi,r12
    lea rsi,[r13+r15]
    mov rdx,r15
    call gpu_qmd_to_v5
    add r12,1024
    add r13,1024
    dec r14d
    jnz .lp
.done:
    sfence
    pop r15
    pop r14
    pop r13
    pop r12
    ret
%endif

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
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .normal_pool
    mov rax,[pending]
    cmp rax,[wide_limit]
    jb .capacity_ok
    ; Count excess launches without writing them. Discard the entire
    ; unsubmitted image and use the already staged private chains.
    inc qword [pending]
    ret
.normal_pool:
    cmp qword [pending],NORMAL_QMDS
    jae bad_shape
.capacity_ok:
%endif
%ifdef PROFILE_QMD
    mov rax,[pending]
    cmp eax,HOST_QMDS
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
    cmp ebx,HOST_QMDS
    jae bad_shape
    shl ebx,10
    add rbx,qmd_host
    mov rdi,rbx
    mov edx,[k_prefetch]
    lea rcx,[rbx+0x100]
    mov r8d,[k_regs]
    mov r9d,[k_shmem]
    call gpu_fill_qmd_base
%ifdef SASS_SM120
%ifndef NO_SM120_L1_NONE
    mov dword [rbx+11*4],0x44000000 ; SM120: L1 write-through, DW5 invalidates L1 on next QMD
%endif
%endif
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
    add rax,256
    mov [rbx+32*4],eax
    shr rax,32
    or eax,(0x30<<19)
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
    lea rdi,[rbx+0x260]
    lea rsi,[args]
    mov ecx,32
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
%ifdef SASS_SM120
    call qmd5_delta
    add rbx,rax
%endif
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
    mov rdx,[pending]
    shl rdx,10
    mov rdi,[qmd_pool]
    mov esi,qmd_host
    call stream_to_gpu
%ifdef SASS_SM120
    mov edi,qmd_host
    mov rsi,[qmd_pool]
    mov edx,[pending]
    call qmd5_sync
%endif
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
%ifdef Q4_BATCH_WIDE
    ; A slot's private pool is smaller than the wide host staging area.
    ; Check before patching the last QMD or uploading to the slot.
    test rax,rax
    jz bad_shape
    cmp rax,DECODE_QMDS
    ja bad_shape
%endif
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
    ; Upload entire decode graph to BAR-mapped VRAM ONCE!
    mov rdx,[dec_tot_cnt]
    shl rdx,10
    mov rdi,[dec_pool]
    mov esi,qmd_host
    call stream_to_gpu
%ifdef SASS_SM120
    ; Mirror the two patchable v03 QMDs in cached host RAM so run_decode_pool never reads BAR VRAM.
    mov rsi,[dec_fwd_cnt]
    dec rsi
    shl rsi,10
    add rsi,qmd_host
    mov edi,dec_last_fwd_v3
    mov ecx,32
    rep movsq
    mov rsi,[dec_tot_cnt]
    dec rsi
    shl rsi,10
    add rsi,qmd_host
    mov edi,dec_last_tot_v3
    mov ecx,32
    rep movsq
    mov edi,qmd_host
    mov rsi,[dec_pool]
    mov edx,[dec_tot_cnt]
    call qmd5_sync
%ifndef NO_D8_PDL
    ; [GHI D8 PDL] Enable Blackwell QMD v5 Programmatic Dependent Launch on every
    ; dec_pool_v5 edge (i -> i+1) whose child is in the 10-kernel S_ACQBULK whitelist.
    call bake_dec_pdl
%endif
%endif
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
    cmp qword [position],DECODE_LONG_POSITION
    setae al
    cmp al,[dec_long]
    jne .rebuild_dec
%ifndef SASS_SM120
    xor eax,eax
    cmp byte [q4_has_indexer],0
    je .chk_dec_sparse
    cmp qword [position],2051
    setae al
.chk_dec_sparse:
    cmp al,[dec_sparse]
    je .geometry_ready
%else
    jmp .geometry_ready
%endif
.rebuild_dec:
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
    mov dword [dec_last_fwd_v3+100],0
    mov dword [dec_last_fwd_v3+44],QMD_DW11_FLAGS
    or dword [dec_last_fwd_v3+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    mov byte [dec_linked],1
    mov edi,dec_last_fwd_v3
    mov rsi,rbx
    mov edx,1
    call qmd5_sync
%else
    mov dword [rbx+100],0
    mov dword [rbx+44],QMD_DW11_FLAGS
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    or eax,QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov byte [dec_linked],1
%endif
.patch_tot_seq:
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    mov rax,[sequence]
%ifdef SASS_SM120
    mov [dec_last_tot_v3+104],rax
    mov edi,dec_last_tot_v3
    mov rsi,rbx
    mov edx,1
    call qmd5_sync
%else
    mov [rbx+104],rax
%ifdef Q4_MIXED
    cmp byte [pair_hold],0
    jne .queue
    cmp dword [slot_queued],0
    je .solo
.queue:
    mov rdi,rbx
    call slot_queue_decode
    pop r12
    pop rbx
    ret
.solo:
%endif
    sfence
%endif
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
    and dword [dec_last_fwd_v3+QMD_DEP0_CTRL_OFF],~QMD_DEP0_LINK
    mov dword [dec_last_fwd_v3+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [dec_last_fwd_v3+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [dec_last_fwd_v3+100],eax
    mov byte [dec_linked],0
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
    mov byte [dec_linked],0
%endif
.patch_fwd_seq:
    mov rax,[sequence]
%ifdef SASS_SM120
    mov [dec_last_fwd_v3+104],rax
    mov edi,dec_last_fwd_v3
    mov rsi,rbx
    mov edx,1
    call qmd5_sync
%else
    mov [rbx+104],rax
    sfence
%endif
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
    mov rdx,rax
    shl rdx,10
    mov rdi,r12
    mov esi,qmd_host
    push rax
    call stream_to_gpu
%ifdef SASS_SM120
    mov edi,qmd_host
    mov rsi,r12
    mov edx,[rsp]
    call qmd5_sync
%endif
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
    mov [rbx+104],rax
    sfence
%ifdef SASS_SM120
    push rdi
    mov rdi,rbx
    mov rsi,rbx
    mov edx,1
    call qmd5_sync
    pop rdi
%endif
    call submit_decode_and_wait
    pop rbx
    ret

; Fast pushbuffer submit for persistent decode pool (INV_GLOBAL_DATA + INV_SKED)
submit_decode_and_wait:
    push rbx
%ifdef Q4_SLOT_ASYNC
    call submit_decode
    jmp decode_wait
submit_decode:
%endif
    mov rbx,rdi
%ifdef SASS_SM120
    call qmd5_delta
    add rbx,rax
%endif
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
%ifdef Q4_SLOT_ASYNC
    jmp gpu_submit_compute
decode_wait:
%else
    call gpu_submit_compute
%endif
%ifdef ABI_AHEAD
    cmp byte [abi_inflight],0
    je .sync
    pop rbx
    ret
.sync:
%endif
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    pop rbx
    ret

%ifdef PROFILE_QMD
section .bss
profile_group: resd 1
profile_ids: resd HOST_QMDS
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

%include "host_pdl.inc"
