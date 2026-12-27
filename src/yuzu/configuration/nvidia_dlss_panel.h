// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Shown under the NVIDIA DLSS setting: which of NVIDIA's files were found, and a button that
// fetches them from NVIDIA's own Streamline release.

#pragma once

#include <QWidget>

class QLabel;
class QPushButton;

class NvidiaDlssPanel : public QWidget {
    Q_OBJECT

public:
    explicit NvidiaDlssPanel(QWidget* parent);

protected:
    void showEvent(QShowEvent* event) override;

private:
    void Refresh();
    void Download();

    QLabel* status;
    QPushButton* download_button;
};
