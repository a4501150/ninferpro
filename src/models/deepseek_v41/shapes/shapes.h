#pragma once

// DeepSeek-V4.1 has no family-specific tuned linear shape tables: EXL3 dense/expert linears use
// the generic dispatch. This header keeps the canonical family layout.

namespace infernix::models::deepseek_v41::shapes {}
