// Hardware-free Device implementation for unit tests.
//
// Performance (instructions/s) and power (W) are arbitrary functions of the
// currently applied cap. The perf counter integrates the rate over real
// (steady) time, which is what DeviceStateAccumulator samples against.
#pragma once

#include <chrono>
#include <functional>
#include <string>
#include <vector>
#include "devices/abstract_device.hpp"

class FakeDevice : public Device
{
public:
    using Model = std::function<double(double capW)>;

    FakeDevice(unsigned minW, unsigned maxW, Model ipsOfCap, Model powerOfCap) :
        minW_(minW), maxW_(maxW), ips_(std::move(ipsOfCap)), power_(std::move(powerOfCap)),
        capW_(maxW), last_(Clock::now()) {}

    std::string getName() const override { return "FakeDevice"; }
    std::pair<unsigned, unsigned> getMinMaxLimitInWatts() const override { return {minW_, maxW_}; }
    double getPowerLimitInWatts() const override { return capW_; }
    void setPowerLimitInMicroWatts(unsigned long limitInMicroW) override
    {
        advance();  // integrate counter with the old cap first
        setCalls_.push_back(limitInMicroW);
        capW_ = limitInMicroW / 1e6;
    }
    void reset() override { advance(); }
    unsigned long long getPerfCounter() const override
    {
        const_cast<FakeDevice*>(this)->advance();
        return static_cast<unsigned long long>(counter_);
    }
    double getCurrentPowerInWatts(std::optional<Domain>) const override { return power_(capW_); }
    void restoreDefaultLimits() override { capW_ = maxW_; }
    std::string getDeviceTypeString() const override { return "fake"; }
    void triggerPowerApiSample() override {}

    // Force the raw counter to an absolute value (simulates restart / file reset).
    void setCounter(unsigned long long v) { advance(); counter_ = static_cast<double>(v); }

    // Every cap (micro-watts) passed to setPowerLimitInMicroWatts, in order.
    const std::vector<unsigned long>& setCalls() const { return setCalls_; }

private:
    using Clock = std::chrono::steady_clock;
    void advance()
    {
        const auto now = Clock::now();
        counter_ += ips_(capW_) * std::chrono::duration<double>(now - last_).count();
        last_ = now;
    }

    unsigned minW_, maxW_;
    Model ips_, power_;
    double capW_;
    double counter_ {0.0};
    Clock::time_point last_;
    std::vector<unsigned long> setCalls_;
};
