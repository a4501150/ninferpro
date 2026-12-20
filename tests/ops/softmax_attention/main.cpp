#include <iostream>

int run_softmax_attention_plain_and_packed_tests();

int main(int argc, char** argv) {
    if (argc != 1) {
        std::cerr << "usage: " << argv[0] << "\n";
        return 2;
    }
    const int failures = run_softmax_attention_plain_and_packed_tests();
    if (failures == 77) return 77;
    std::cout << (failures == 0 ? "softmax_attention: PASS\n" : "softmax_attention: FAIL\n");
    return failures == 0 ? 0 : 1;
}
