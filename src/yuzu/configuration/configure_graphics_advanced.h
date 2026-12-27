// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>
#include <vector>
#include <QWidget>
#include "yuzu/configuration/configuration_shared.h"

namespace Core {
class System;
}

namespace Ui {
class ConfigureGraphicsAdvanced;
}

namespace ConfigurationShared {
class Builder;
class Widget;
}

class ConfigureGraphicsAdvanced : public ConfigurationShared::Tab {
    Q_OBJECT

public:
    explicit ConfigureGraphicsAdvanced(
        const Core::System& system_, std::shared_ptr<std::vector<ConfigurationShared::Tab*>> group,
        const ConfigurationShared::Builder& builder, QWidget* parent = nullptr);
    ~ConfigureGraphicsAdvanced() override;

    void ApplyConfiguration() override;
    void SetConfiguration() override;

    void ExposeComputeOption();
    /// Shows the NVIDIA-only settings; they are hidden without an NVIDIA GPU.
    void ExposeNvidiaOptions();

    /// Anka's setups (configure_nx2perf.h): the Reactive Flushing box, as if clicked.
    /// False when the box can't change (a game is running).
    bool SetReactiveFlushing(bool on, bool barrier_on);

private:
    void Setup(const ConfigurationShared::Builder& builder);
    void changeEvent(QEvent* event) override;
    void RetranslateUI();

    std::unique_ptr<Ui::ConfigureGraphicsAdvanced> ui;

    const Core::System& system;

    std::vector<std::function<void(bool)>> apply_funcs;

    QWidget* checkbox_enable_compute_pipelines{};
    ConfigurationShared::Widget* reactive_flushing{};
    ConfigurationShared::Widget* barrier_feedback_loops{};
    ConfigurationShared::Widget* nvidia_reflex{};
    ConfigurationShared::Widget* nvidia_reflex_fps_limit{};
    std::vector<QWidget*> nvidia_dlss_rows;
};
