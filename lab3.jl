using CairoMakie
using FFTW
using DelimitedFiles
using Printf

const fs = 100.0
const N = 51
const M = (N - 1) ÷ 2
const fc = 25.0
const output = joinpath(@__DIR__, "results")
mkpath(output)

# Фильтрация по разностному уравнению. До начала сигнала x[n] = 0.
function filter_signal(x, h)
    y = zeros(length(x))
    for n in eachindex(x)
        for k in 0:min(n - 1, length(h) - 1)
            y[n] += h[k + 1] * x[n - k]
        end
    end
    return y
end

function lowpass(cutoff)
    h = zeros(N)
    for n in 0:N - 1
        k = n - M
        h[n + 1] = k == 0 ? 2cutoff / fs : sin(2pi * cutoff * k / fs) / (pi * k)
    end
    window = 0.54 .- 0.46 .* cos.(2pi .* (0:N - 1) ./ (N - 1))
    h .*= window
    return h ./ sum(h)
end

function response(h, frequencies)
    H = zeros(ComplexF64, length(frequencies))
    for i in eachindex(frequencies)
        for k in 0:length(h) - 1
            H[i] += h[k + 1] * exp(-2pi * im * frequencies[i] * k / fs)
        end
    end
    return H
end

function unwrap_phase(H)
    phase = angle.(H)
    for i in 2:length(phase)
        while phase[i] - phase[i - 1] > pi
            phase[i] -= 2pi
        end
        while phase[i] - phase[i - 1] < -pi
            phase[i] += 2pi
        end
    end
    return phase
end

function spectrum(x)
    L = length(x)
    amplitudes = 2 .* abs.(fft(x)[1:L ÷ 2 + 1]) ./ L
    amplitudes[1] /= 2
    if iseven(L)
        amplitudes[end] /= 2
    end
    return (0:L ÷ 2) .* fs ./ L, amplitudes
end

function characteristics(f, H)
    amplitude = abs.(H)
    passband = amplitude[f .<= 20]
    stopband = amplitude[f .>= 30]
    ripple = 20log10(maximum(passband) / minimum(passband))
    stop_level = 20log10(maximum(stopband))

    # Примерные границы переходной области.
    f90 = 0.0
    f10 = 0.0

    for i in eachindex(f)
        if amplitude[i] < 0.9
            f90 = f[i]
            break
        end
    end

    for i in eachindex(f)
        if amplitude[i] < 0.1
            f10 = f[i]
            break
        end
    end

    # Для лабораторной достаточно десятых долей герца.
    f90 = round(f90, digits=1)
    f10 = round(f10, digits=1)
    width = round(f10 - f90, digits=1)
    return ripple, stop_level, width, f90, f10
end

const colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
const styles = [:solid, :dash, :dot, :dashdot]
set_theme!(Theme(fontsize=20,
    Axis=(xgridcolor=(:black, 0.10), ygridcolor=(:black, 0.10),
        topspinevisible=false, rightspinevisible=false)))

function plot_values(x, y, title, filename;
    xlabel="n, отсчёты", ylabel="h[n]", points=false, ylimits=nothing)
    fig = Figure(size=(1100, 540))
    ax = Axis(fig[1, 1], xlabel=xlabel, ylabel=ylabel, title=title)
    if ylimits !== nothing
        ylims!(ax, ylimits...)
    end
    lines!(ax, x, y, color=colors[1], linewidth=2)
    if points
        scatter!(ax, x, y, color=colors[1], markersize=8)
    end
    save(joinpath(output, filename), fig)
    return fig
end

function main()
    # 1.1. Дискретный прототип АЧХ и обратное ДПФ.
    f_samples = (0:N - 1) .* fs ./ N
    prototype = Float64.((f_samples .<= fc) .| (f_samples .>= fs - fc))
    h_complex = ifft(prototype)
    h_zero = real.(h_complex)
    h_rect = circshift(h_zero, M)
    println("Единичных отсчётов прототипа: ", count(==(1), prototype))
    plot_values(f_samples, prototype, "Дискретный прототип АЧХ", "01_prototype.png",
        xlabel="f, Гц", ylabel="H[m]", points=true)
    plot_values(0:N - 1, h_zero, "Результат обратного ДПФ", "02_idft.png", points=true)
    plot_values(0:N - 1, h_rect, "Импульсная характеристика после сдвига", "03_shift.png", points=true)

    f = collect(0:0.002:fs / 2)
    H_rect = response(h_rect, f)
    fig = Figure(size=(1100, 570))
    ax = Axis(fig[1, 1], xlabel="f, Гц", ylabel="|H(f)|", title="ФНЧ без окна и дискретный прототип")
    lines!(ax, f, abs.(H_rect), color=colors[1], linewidth=2, label="Реальная АЧХ")
    mask = f_samples .<= fs / 2
    scatter!(ax, f_samples[mask], prototype[mask], color=colors[2], marker=:rect,
        markersize=10, label="Прототип")
    axislegend(ax, position=:lb)
    save(joinpath(output, "04_response.png"), fig)

    n = 0:N - 1
    windows = [ones(N),
        0.5 .- 0.5 .* cos.(2pi .* n ./ (N - 1)),
        0.54 .- 0.46 .* cos.(2pi .* n ./ (N - 1)),
        0.42 .- 0.5 .* cos.(2pi .* n ./ (N - 1)) .+
            0.08 .* cos.(4pi .* n ./ (N - 1))]
    names = ["Прямоугольное", "Ханна", "Хэмминга", "Блэкмана"]
    filters = [h_rect .* w ./ sum(h_rect .* w) for w in windows]
    responses = [response(h, f) for h in filters]
    metrics = zeros(4, 5)
    fig = Figure(size=(1100, 650))
    ax = Axis(fig[1, 1], xlabel="f, Гц", ylabel="20 lg |H(f)|, дБ",
        title="Влияние окна на АЧХ ФНЧ", limits=(0, 50, -110, 5))
    for i in 1:4
        metrics[i, :] .= characteristics(f, responses[i])
        lines!(ax, f, 20 .* log10.(max.(abs.(responses[i]), 1e-12)),
            color=colors[i], linestyle=styles[i], linewidth=2, label=names[i])
    end
    axislegend(ax, position=:lb)
    save(joinpath(output, "05_windows.png"), fig)
    writedlm(joinpath(output, "windows.csv"),
        ["window" "ripple_db" "stop_db" "width_hz" "f90_hz" "f10_hz";
            names metrics], ',')

    # Развёрнутая фаза показана только там, где модуль не близок к нулю.
    phase_rect = unwrap_phase(H_rect)
    phase_plot = copy(phase_rect)
    phase_plot[abs.(H_rect) .< 1e-4] .= NaN
    plot_values(f, phase_plot, "ФЧХ ФНЧ без окна", "06_phase.png",
        xlabel="f, Гц", ylabel="φ(f), рад")

    h_lp = filters[3]
    t = collect(0:299) ./ fs
    x = sin.(2pi * 5 .* t) .+ sin.(2pi * 15 .* t) .+ sin.(2pi * 40 .* t)
    y_lp = filter_signal(x, h_lp)
    fig = Figure(size=(1100, 720))
    ax1 = Axis(fig[1, 1], xlabel="t, с", ylabel="x[n]", title="Входной сигнал")
    lines!(ax1, t, x, color=colors[1], linewidth=2)
    ax2 = Axis(fig[2, 1], xlabel="t, с", ylabel="y[n]", title="Выход ФНЧ, окно Хэмминга")
    lines!(ax2, t, y_lp, color=colors[1], linewidth=2)
    save(joinpath(output, "07_signals.png"), fig)

    # Срез n = 100:299 содержит 200 отсчётов после переходного процесса.
    steady = 101:300
    sf, sx = spectrum(x[steady])
    _, sy = spectrum(y_lp[steady])
    fig = Figure(size=(1100, 640))
    ax = Axis(fig[1, 1], xlabel="f, Гц", ylabel="Амплитуда",
        title="Спектры на установившемся участке 1 ≤ t < 3 с")
    lines!(ax, sf, sx, color=colors[1], linewidth=2, label="Вход")
    lines!(ax, sf, sy, color=colors[2], linestyle=:dash, linewidth=2, label="Выход ФНЧ")
    axislegend(ax)
    save(joinpath(output, "08_spectra.png"), fig)

    phase_lp = unwrap_phase(responses[3])
    group_delay = -diff(phase_lp) ./ (2pi .* diff(f) ./ fs)
    f_group = (f[1:end - 1] .+ f[2:end]) ./ 2
    pass_mask = f_group .<= 20
    plot_values(f_group[pass_mask], group_delay[pass_mask],
        "Групповая задержка ФНЧ в полосе пропускания", "09_delay.png",
        xlabel="f, Гц", ylabel="τg, отсчёты", ylimits=(24, 26))

    # 1.3. Сдвиг спектра аналитического ФНЧ-прототипа.
    h_hp = lowpass(fs / 2 - 30) .* (-1.0).^(n .- M)
    f0 = (10 + 25) / 2
    h_bp = 2 .* lowpass((25 - 10) / 2) .* cos.(2pi * f0 .* (n .- M) ./ fs)
    H_hp = response(h_hp, f)
    H_bp = response(h_bp, f)
    for (name, h, H, filename) in [("ФВЧ, срез 30 Гц", h_hp, H_hp, "10_highpass.png"),
        ("Полосовой фильтр, 10–25 Гц", h_bp, H_bp, "11_bandpass.png")]
        fig = Figure(size=(1100, 750))
        ax1 = Axis(fig[1, 1], xlabel="n, отсчёты", ylabel="h[n]", title=name)
        lines!(ax1, n, h, color=colors[1], linewidth=2)
        scatter!(ax1, n, h, color=colors[1], markersize=8)
        ax2 = Axis(fig[2, 1], xlabel="f, Гц", ylabel="|H(f)|", title="Амплитудно-частотная характеристика")
        lines!(ax2, f, abs.(H), color=colors[1], linewidth=2)
        save(joinpath(output, filename), fig)
    end

    y_hp = filter_signal(x, h_hp)
    y_bp = filter_signal(x, h_bp)
    harmonics = [5.0, 15.0, 40.0]
    all_h = [h_lp, h_hp, h_bp]
    all_y = [y_lp, y_hp, y_bp]
    filter_names = ["ФНЧ", "ФВЧ", "Полосовой"]
    harmonic_table = zeros(3, 6)
    fig = Figure(size=(1100, 950))
    for i in 1:3
        _, amplitudes = spectrum(all_y[i][steady])
        calculated = abs.(response(all_h[i], harmonics))
        for j in 1:3
            bin = round(Int, harmonics[j] * length(steady) / fs) + 1
            harmonic_table[i, 2j - 1] = amplitudes[bin]
            harmonic_table[i, 2j] = calculated[j]
        end
        ax = Axis(fig[i, 1], xlabel="f, Гц", ylabel="Амплитуда", title=filter_names[i])
        lines!(ax, sf, amplitudes, color=colors[1], linewidth=2)
    end
    save(joinpath(output, "12_filter_spectra.png"), fig)
    writedlm(joinpath(output, "harmonics.csv"),
        ["filter" "a5" "H5" "a15" "H15" "a40" "H40";
            filter_names harmonic_table], ',')
    writedlm(joinpath(output, "coefficients.csv"),
        ["n" "rect" "hann" "hamming" "blackman" "highpass" "bandpass";
            n filters[1] filters[2] h_lp filters[4] h_hp h_bp], ',')
    writedlm(joinpath(output, "signals.csv"),
        ["t" "input" "lowpass" "highpass" "bandpass"; t x y_lp y_hp y_bp], ',')
    writedlm(joinpath(output, "responses.csv"),
        ["f" "rect" "hann" "hamming" "blackman" "highpass" "bandpass";
            f abs.(responses[1]) abs.(responses[2]) abs.(responses[3]) abs.(responses[4]) abs.(H_hp) abs.(H_bp)], ',')
    writedlm(joinpath(output, "prototype.csv"),
        ["f" "H" "h_zero"; f_samples prototype h_zero], ',')

end

main()
