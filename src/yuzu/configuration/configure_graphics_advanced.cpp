// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <vector>
#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QVBoxLayout>
#include <qnamespace.h>
#include "common/settings.h"
#include "core/core.h"
#include "qt_common/config/shared_translation.h"
#include "ui_configure_graphics_advanced.h"
#include "yuzu/configuration/configuration_shared.h"
#include "yuzu/configuration/configure_graphics_advanced.h"
#ifdef ENABLE_NVIDIA_DLSS
#include "yuzu/configuration/nvidia_dlss_panel.h"
#endif
#include "yuzu/configuration/shared_widget.h"

ConfigureGraphicsAdvanced::ConfigureGraphicsAdvanced(
    const Core::System& system_, std::shared_ptr<std::vector<ConfigurationShared::Tab*>> group_,
    const ConfigurationShared::Builder& builder, QWidget* parent)
    : Tab(group_, parent), ui{std::make_unique<Ui::ConfigureGraphicsAdvanced>()}, system{system_} {

    ui->setupUi(this);

    Setup(builder);

    SetConfiguration();

    checkbox_enable_compute_pipelines->setVisible(false);
    if (nvidia_reflex != nullptr) {
        nvidia_reflex->setVisible(false);
    }
    if (nvidia_reflex_fps_limit != nullptr) {
        nvidia_reflex_fps_limit->setVisible(false);
    }
    for (QWidget* const row : nvidia_dlss_rows) {
        row->setVisible(false);
    }
}

ConfigureGraphicsAdvanced::~ConfigureGraphicsAdvanced() = default;

void ConfigureGraphicsAdvanced::SetConfiguration() {}

void ConfigureGraphicsAdvanced::Setup(const ConfigurationShared::Builder& builder) {
    auto& normal_layout = *ui->normal_target->layout();

    // A map will sort the data for us
    std::map<u32, QWidget*> normal_hold{};
    std::vector<ConfigurationShared::Widget*> dlss_options;
    QCheckBox* dlss_box = nullptr;

    for (auto setting :
         Settings::values.linkage.by_category[Settings::Category::RendererAdvanced]) {
#ifndef ENABLE_NVIDIA_DLSS
        if (setting->Id() == Settings::values.nvidia_dlss.Id() ||
            setting->PairedSetting() == &Settings::values.nvidia_dlss) {
            continue;
        }
#endif
        ConfigurationShared::Widget* widget = builder.BuildWidget(setting, apply_funcs);

        if (widget == nullptr) {
            continue;
        }
        if (!widget->Valid()) {
            widget->deleteLater();
            continue;
        }

        const auto id = setting->Id();

#ifdef ENABLE_NVIDIA_DLSS
        if (id == Settings::values.nvidia_dlss.Id()) {
            // NVIDIA's files and their download button go under the checkbox.
            QWidget* const group = new QWidget(this);
            QVBoxLayout* const group_layout = new QVBoxLayout(group);
            group_layout->setContentsMargins(0, 0, 0, 0);
            group_layout->addWidget(widget);
            NvidiaDlssPanel* const panel = new NvidiaDlssPanel(group);
            group_layout->addWidget(panel);
            dlss_box = widget->checkbox;
            panel->setVisible(dlss_box->isChecked());
            connect(dlss_box, &QCheckBox::toggled, panel, &QWidget::setVisible);
            nvidia_dlss_rows.push_back(group);
            normal_hold.emplace(id, group);
            continue;
        }
#endif
        if (setting->PairedSetting() == &Settings::values.nvidia_dlss) {
            dlss_options.push_back(widget);
            nvidia_dlss_rows.push_back(widget);
        }

        normal_hold.emplace(id, widget);

        // Keep track of enable_compute_pipelines so we can display it when needed
        if (setting->Id() == Settings::values.enable_compute_pipelines.Id()) {
            checkbox_enable_compute_pipelines = widget;
        }
        if (setting->Id() == Settings::values.use_reactive_flushing.Id()) {
            reactive_flushing = widget;
        }
        if (setting->Id() == Settings::values.barrier_feedback_loops.Id()) {
            barrier_feedback_loops = widget;
        }
        if (setting->Id() == Settings::values.nvidia_reflex.Id()) {
            nvidia_reflex = widget;
        }
        if (setting->Id() == Settings::values.nvidia_reflex_fps_limit.Id()) {
            nvidia_reflex_fps_limit = widget;
        }
    }

    // The limit is part of Reflex: grayed out while it is Off
    if (nvidia_reflex != nullptr && nvidia_reflex->combobox != nullptr &&
        nvidia_reflex_fps_limit != nullptr) {
        auto* const combobox = nvidia_reflex->combobox;
        auto* const limit = nvidia_reflex_fps_limit;
        limit->SetDataEnabled(combobox->currentIndex() != 0);
        connect(combobox, qOverload<int>(&QComboBox::currentIndexChanged), this,
                [limit](int index) { limit->SetDataEnabled(index != 0); });
    }

    if (dlss_box != nullptr) {
        for (ConfigurationShared::Widget* const row : dlss_options) {
            row->SetDataEnabled(dlss_box->isChecked());
            connect(dlss_box, &QCheckBox::toggled, row,
                    [row](bool checked) { row->SetDataEnabled(checked); });
        }
    }

    for (const auto& [id, widget] : normal_hold) {
        normal_layout.addWidget(widget);
    }
}

void ConfigureGraphicsAdvanced::ApplyConfiguration() {
    const bool is_powered_on = system.IsPoweredOn();
    for (const auto& func : apply_funcs) {
        func(is_powered_on);
    }
}

void ConfigureGraphicsAdvanced::changeEvent(QEvent* event) {
    if (event->type() == QEvent::LanguageChange) {
        RetranslateUI();
    }

    QWidget::changeEvent(event);
}

void ConfigureGraphicsAdvanced::RetranslateUI() {
    ui->retranslateUi(this);
}

bool ConfigureGraphicsAdvanced::SetReactiveFlushing(bool on, bool barrier_on) {
    if (reactive_flushing == nullptr || reactive_flushing->checkbox == nullptr ||
        !reactive_flushing->checkbox->isEnabled()) {
        return false;
    }
    reactive_flushing->checkbox->setChecked(on);
    if (barrier_on && barrier_feedback_loops != nullptr &&
        barrier_feedback_loops->checkbox != nullptr) {
        barrier_feedback_loops->checkbox->setChecked(true);
    }
    return true;
}

void ConfigureGraphicsAdvanced::ExposeNvidiaOptions() {
    if (nvidia_reflex != nullptr) {
        nvidia_reflex->setVisible(true);
    }
    if (nvidia_reflex_fps_limit != nullptr) {
        nvidia_reflex_fps_limit->setVisible(true);
    }
    for (QWidget* const row : nvidia_dlss_rows) {
        row->setVisible(true);
    }
}

void ConfigureGraphicsAdvanced::ExposeComputeOption() {
    checkbox_enable_compute_pipelines->setVisible(true);
}
