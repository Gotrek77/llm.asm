; R36 = alpha -> exp(A * softplus(alpha + dt_bias)).
; Interleave R37 = sigmoid(beta).
    ; Exact softplus(alpha + dt_bias) -> g = exp(A * softplus) (wait bar 3+5 = mask 40)
    S_FADD_R            R36, R36, R23, CTRL_WAIT(40, 4) ; x = alpha + dt_bias
    S_FMUL_I            R37, R37, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMAX_ABS_R        R39, RZ, R36, CTRL_ALU(4)       ; |x|
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(3, 1) ; exp(-beta)
    S_FMUL_I            R39, R39, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(5, 4) ; u = exp(-|x|)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R40, R39, F32_ONE, CTRL_WAIT(32, 4) ; 1 + u
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(3, 1) ; beta_sig (bar 3)
    ; Kahan low-part recovery for ln(1 + u):
    S_FADD_I            R41, R40, 0xbf800000, CTRL_ALU(4) ; (1+u) - 1
    S_MUFU              MUFU_RCP, R42, R40, CTRL_WR(5, 1) ; 1/(1+u)
    S_FSUB_R            R41, R39, R41, CTRL_ALU(4)      ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, R39, R40, CTRL_WR(0, 1) ; log2(1+u) (bar 0)
    S_FMUL_R            R41, R41, R42, CTRL_WAIT(32, 4) ; lo / (1+u)
    S_FMAX_R            R36, R36, RZ, CTRL_ALU(1)       ; max(x, 0)
    S_FFMA_I            R39, R39, F32_LN2, R41, CTRL_WAIT(1, 6) ; ln(1+u)
    S_FADD_R            R36, R36, R39, CTRL_ALU(4)      ; softplus(x)
    S_FMUL_R            R36, R36, R22, CTRL_ALU(4)      ; A * softplus(x)
    S_FMUL_I            R36, R36, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(5, 1) ; g = exp(...) (bar 5)
