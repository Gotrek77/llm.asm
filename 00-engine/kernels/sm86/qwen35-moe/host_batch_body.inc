; Shared projections use dense rows at the start of the CHUNK buffers.
section .bss
body_enabled: resb 1
body_baking: resb 1
body_stripes: resb SLOT_MAX
body_q5: resd 1
body_q8: resd 1
body_q6: resd 1
%include "host_batch_wide.inc"
section .text

; Validate the kernel ABI before building a shared graph. Fall back to
; independent graphs when layer shapes, weight layouts or scratch differ.
body_supported:
    cmp byte [use_imma],0
    je .no
    cmp byte [mtp_ready],0
    jne .no
    cmp qword [hc_dim],8192
    jne .no
    cmp qword [vocab],262144
    ja .no
    mov rdx,[lm_head]
    cmp dword [rdx+tensor.type],14
    jne .no
    cmp dword [rdx+tensor.k],2048
    jne .no
    mov eax,[vocab]
    cmp [rdx+tensor.n],eax
    jne .no
    ; Stripe scratch aliases the idle prefill MoE output arena.
    cmp byte [kv_half],1
    jne .no
    cmp qword [hdim],256
    jne .no
    cmp qword [nhead],16
    jne .no
    cmp qword [nkv],2
    jne .no
    cmp qword [topk],8
    jne .no
%if (CHUNK*8*2048*4) < (SLOT_MAX*16*33792)
    jmp .no
%endif
    cmp qword [nlayer],1
    jb .no
    cmp qword [nlayer],64
    ja .no
    cmp qword [dim],2048
    jne .no
    cmp qword [hc_lr],256
    jne .no
    cmp qword [convwidth],8192
    jne .no
    cmp qword [keywidth],2048
    jne .no
    cmp qword [hkey],16
    jne .no
    cmp qword [hvalue],32
    jne .no
    cmp qword [valuewidth],4096
    jne .no
    cmp qword [qwidth],4096
    jne .no
    cmp qword [experts],256
    jne .no
%macro BODY_HC 3
    mov rdx,[%1]
    cmp dword [rdx+tensor.k],%2
    jne .no
    cmp dword [rdx+tensor.n],%3
    jne .no
    cmp qword [rdx+tensor.imma],0
    jne .no
%endmacro
    BODY_HC out_hc_down,8192,256
    BODY_HC out_hc_up,256,8192
    mov rdx,[out_hc_down]
    cmp dword [rdx+tensor.type],8
    jne .no
    mov rdx,[out_hc_up]
    cmp dword [rdx+tensor.type],8
    jne .no
    mov ecx,layers
%macro BODY_WEIGHT 2-3 0
    mov rdx,[rcx+%1]
    cmp dword [rdx+tensor.type],%2
    jne .no
%if %3
    cmp qword [rdx+tensor.imma],0
    je .no
%endif
%endmacro
.layer:
    BODY_WEIGHT HC_AD,8
    BODY_WEIGHT HC_FD,8
    BODY_WEIGHT HC_AU,14
    BODY_WEIGHT HC_FU,14
    BODY_HC rcx+HC_AD,8192,256
    BODY_HC rcx+HC_FD,8192,256
    BODY_HC rcx+HC_AI,8192,4
    BODY_HC rcx+HC_FI,8192,4
    BODY_HC rcx+HC_AU,256,8192
    BODY_HC rcx+HC_FU,256,8192
    BODY_WEIGHT HC_AI,8
    BODY_WEIGHT HC_FI,8
    cmp qword [rcx+QKV],0
    je .full
    BODY_WEIGHT QKV,13
    BODY_WEIGHT Z,13
    ; Separate planar gates would add two DP4A launches per GDN layer.
    ; Only the non-planar slices fit this graph's launch budget.
    BODY_WEIGHT ALPHA,8
    cmp qword [rdx+tensor.imma],0
    jne .no
    BODY_WEIGHT BETA,8
    cmp qword [rdx+tensor.imma],0
    jne .no
    BODY_WEIGHT SO,8,1
    jmp .next
.full:
    BODY_WEIGHT WQ,8,1
    BODY_WEIGHT WK,8,1
    BODY_WEIGHT WV,8,1
    BODY_WEIGHT WO,8,1
.next:
    add rcx,320
    imul rax,[nlayer],320
    add rax,layers
    cmp rcx,rax
    jb .layer
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%unmacro BODY_WEIGHT 2-3
%unmacro BODY_HC 3

; Visit dense rows in reverse. Long attention uses sv as stripe scratch
; after caching V, so only the lower addresses still contain live V rows.
%macro BODY_OFFSET 3
    mov rax,[%3]
    shl rax,2
    %1 [%2],rax
%endmacro
%macro BODY_ROWS 2
%ifidni %1,ple
    BODY_OFFSET %2,sR,hc_dim
%elifidni %1,gdn
    BODY_OFFSET %2,sqkv,convwidth
    BODY_OFFSET %2,sa,hvalue
    %2 [sb],rax
    BODY_OFFSET %2,sz,valuewidth
    %2 [snorm],rax
%elifidni %1,attn
    BODY_OFFSET %2,sqkv,qwidth
    %2 [sqkv],rax               ; Q and gate
    %2 [snorm],rax
    BODY_OFFSET %2,sk,kvwidth
    %2 [sv],rax
%elifidni %1,ffn
    BODY_OFFSET %2,sR,hc_dim
    BODY_OFFSET %2,sx_norm,dim
    %2 qword [s_hc_inj],16
%endif
%endmacro

%macro BODY_SPLIT 1
    cmp byte [body_baking],0
    je %%done
    mov qword [batch],1
    mov ecx,[wide_live]
    dec ecx
    mov [wide_row],ecx
    mov edi,[wide_ids+rcx*4]
%%offset:
    BODY_ROWS %1,add
    dec ecx
    jnz %%offset
    call slot_select
%%done:
%endmacro

%macro BODY_JOIN 2
    cmp byte [body_baking],0
    je %%done
    mov ecx,[wide_row]
    test ecx,ecx
    jz %%both
    BODY_ROWS %1,sub
    dec ecx
    mov [wide_row],ecx
    mov edi,[wide_ids+rcx*4]
    call slot_select
%ifidni %1,ffn
    ; The FFN writes new values to the same sgate address for each row.
    mov qword [decode_q_input],0
%endif
    jmp %2
%%both:
    mov eax,[wide_live]
    mov [batch],rax
%%done:
%endmacro
