`timescale 1ps/1ps
// Exercise the original vector testbench and scoreboard with a stalled sink.
// The two ready signals represent independently blocked GEMV destinations.
module tb_norm_stall #(parameter string VEC_PATH = "vec_vec_norm.txt");
    tb_sllm_kernels #(.VEC_PATH(VEC_PATH)) bench();
    integer frames = 0, transfers = 0, stalls = 0, last_stalls = 0, held_last = 0;
    reg pending = 0;
    reg [64:0] payload;
    always @(negedge bench.clk) begin
        bench.out_r = ((bench.cc % 5) != 2) && ((bench.cc % 7) > 1);
        // Force at least three blocked cycles on every last beat as well.
        if (bench.out_v && bench.out_l && held_last < 3)
            bench.out_r = 0;
    end
    always @(posedge bench.clk) begin
        if (bench.rst_n) begin
            if (bench.cc > 200000)
                $fatal(1, "Stalled normalization timeout after %0d frames", frames);
            if (pending && (bench.out_v !== 1'b1 || {bench.out_l, bench.out_d} !== payload))
                $fatal(1, "Unstable blocked transfer at clock %0d", bench.cc);
            pending = bench.out_v && !bench.out_r;
            payload = {bench.out_l, bench.out_d};
            if (pending) begin
                stalls++;
                if (bench.out_l) begin
                    held_last++;
                    last_stalls++;
                end
            end
            if (bench.out_v && bench.out_r) begin
                transfers++;
                if (bench.out_l) begin
                    if (held_last < 3)
                        $fatal(1, "Missing last-beat stall at frame %0d", frames);
                    frames++;
                    held_last = 0;
                    $display("STALLED frames=%0d transfers=%0d blocked=%0d blocked_last=%0d",
                             frames, transfers, stalls, last_stalls);
                end
            end
        end
    end
endmodule
