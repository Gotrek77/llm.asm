; ============================================================================
; runtime/ops/families/programs.asm - the graph programs the op runtime
; carries (each family's source, families/<family>.asm, written by the
; macros of opg.inc), and the table it picks one from by the GGUF's
; general.architecture.
; ============================================================================
bits 64
default rel
global prog_table, prog_table_end

section .data
align 8
prog_table:
    dq prog_qwen3
    dq prog_qwen35
    dq prog_qwen2
prog_table_end:

section .rodata
align 8
prog_qwen3:
%include "qwen3.asm"
align 8
prog_qwen35:
%include "qwen35.asm"
align 8
prog_qwen2:
%include "qwen2.asm"
