// A kernel-counter drop (worker restart, reset() deleting count files) must
// start a new baseline instead of freezing the delta at 0 or wrapping.
#include <memory>
#include "check.hpp"
#include "fake_device.hpp"
#include "device_state.hpp"

int main()
{
    auto zero = [](double) { return 0.0; };  // counter moves only via setCounter
    auto dev = std::make_shared<FakeDevice>(100, 250, zero, zero);
    std::shared_ptr<Device> base = dev;
    DeviceStateAccumulator acc(base);

    auto step = [&](unsigned long long counter) {
        dev->setCounter(counter);
        acc.sample();
        return acc.getCurrentPowerAndPerf().instructionsCount_;
    };

    CHECK(step(1000) == 1000.0);   // first reading counted from 0
    CHECK(step(1500) == 500.0);    // normal growth
    CHECK(step(200) == 200.0);     // drop: new baseline, reading counted from 0
    CHECK(step(300) == 100.0);     // growth continues from the new baseline
    CHECK(step(300) == 0.0);       // idle
    CHECK(step(0) == 0.0);         // reset to zero
    CHECK(step(50) == 50.0);
    return TEST_RESULT();
}
