% close all; 
clear; clc;

%% 配置参数
fs  = 16000;
T   = 3;
t   = 0:1/fs:T;
N   = length(t);
Len_N = 512;

%% 训练路径：d20 + d100
path_dir = 'E:/NTU/Test/HeadphonePathMeasurement/Recording/Primary/PriPathModels_E';
% train_files = {'PriPath_Pri_d100_180.mat', 'PriPath_Pri_d50_225.mat',...
%     'PriPath_Pri_d20_180.mat', 'PriPath_Pri_d100_135.mat'};

% train_files = {'PriPath_Pri_d50_0.mat', 'PriPath_Pri_d20_45.mat',...
%     'PriPath_Pri_d100_90.mat', 'PriPath_Pri_d50_135.mat',...
%     'PriPath_Pri_d20_180.mat', 'PriPath_Pri_d100_225.mat',...
%     'PriPath_Pri_d50_270.mat', 'PriPath_Pri_d100_315.mat'};

train_files = {'PriPath_Pri_d50_0.mat', 'PriPath_Pri_d100_90.mat',...
    'PriPath_Pri_d100_135.mat','PriPath_Pri_d50_225.mat',...
    'PriPath_Pri_d100_270.mat', 'PriPath_Pri_d20_45.mat'};

% train_files = {'PriPath_Pri_d100_90.mat',...
%     'PriPath_Pri_d100_135.mat','PriPath_Pri_d20_45.mat'};

% 读取电→参考路径 (ch2)
%         电→误差路径  (ch4)
all_ref_path = cell(length(train_files), 1);
all_err_path = cell(length(train_files), 1);

for k = 1:length(train_files)
    dat = load(fullfile(path_dir, train_files{k}));
    G = dat.G_matrix;  % 4列：LL, LR, RL, RR

    % 提取 refL（ch2） 和 errL（ch4）路径，电信号从 ch1 发出
    % 所以使用 G_matrix 的第1列（ch1→ch2）和第3列（ch1→ch4）
    h_refL = resample(G(:,1),  fs, 48000);  % ch1→ch2
    h_refR = resample(G(:,2),  fs, 48000);  % ch1→ch3
    h_err = resample(G(:,3),  fs, 48000);  % 电→errL
    all_ref_path{k} = [h_refL, h_refR]; 
    all_err_path{k} = h_err; 
end

% 读取并重采样次级路径 S（从 ref 到 err）
sec_path_file = 'E:/NTU/Test/HeadphonePathMeasurement/Recording/Secondary/SecPathModels/SecPath_firmed.mat';
sec_dat = load(sec_path_file);
sec_key = fieldnames(sec_dat);
S_48k = sec_dat.(sec_key{1})(:,1);  % S: ref → err
S = resample(S_48k, fs, 48000);

% broadband noise
white = randn(N, 1);
broadband_filter = fir1(512, [0.015 0.25]);  % 120Hz–2kHz

% 构造训练样本
N_epcho = 4096 * 50;
Fx_data = zeros(Len_N * 2, N_epcho);  % 双通道拼接
Di_data = zeros(Len_N, N_epcho);

for jj = 1:N_epcho
    idx = randi(length(train_files));
    P_ref = all_ref_path{idx};  % 电→refL 和 refR（需改为 cell{idx}{1} 和 cell{idx}{2}）
    P_err = all_err_path{idx};  % 电→errL

    % 分离 refL 和 refR
    P_ref_L = P_ref(:,1);  % 电→refL = ch1→ch2
    P_ref_R = P_ref(:,2);  % 电→refR = ch1→ch3

    broadband = filter(broadband_filter, 1, white);  % 电信号

    % 控制输入路径（参考信号）：x' = S * P_ref * x
    x_ref_L = filter(P_ref_L, 1, broadband);       % 电→refL
    x_ref_R = filter(P_ref_R, 1, broadband);       % 电→refR
    xprime_L = filter(S, 1, x_ref_L);              % refL→err
    xprime_R = filter(S, 1, x_ref_R);              % refR→err

    % 误差信号路径：d = P_err * x
    d = filter(P_err, 1, broadband);               % 电→err

    idx_cut = randi([Len_N, length(d)]);
    Di_data(:,jj) = d(idx_cut - Len_N + 1:idx_cut);
    
    % 拼接 2 通道参考信号（垂直拼接为一列）
    x1 = xprime_L(idx_cut - Len_N + 1:idx_cut);
    x2 = xprime_R(idx_cut - Len_N + 1:idx_cut);
    Fx_data(:,jj) = [x1; x2];  % (2×Len_N)×N_epcho
end

% save('MetaTrainData_2ref_4P_4Ang.mat','Fx_data','Di_data');
%% 训练 MAML 滤波器
a = MAML_Nstep_forget_MultiRef(Len_N, 2);  % 第二个参数为通道数
Er_train = zeros(N_epcho, 1);
mu     = 0.003;
lamda  = 0.99;
epslon = 0.5;

for jj = 1:N_epcho
    Fx_input_stacked = Fx_data(:, jj);              % [2*Len_N × 1]
    Fx_input = reshape(Fx_input_stacked, [], 2);    % [Len_N × 2]

    Di_input = Di_data(:, jj);                      % [Len_N × 1]

    [a, Er_train(jj)] = a.MAML_initial(Fx_input, Di_input, mu, lamda, epslon);
end

figure;
plot(Er_train); grid on;
xlabel('Epoch'); ylabel('Residual error');
title('Learning curve of the modified MAML algorithm (Multi-Reference)');
Wc = a.Phi;  % 输出为 [2*Len_N × 1] 的 stacked control filter
% save('Weigth_initiate_2Ref_3P_Front.mat','Wc');


%% 测试 d50 路径 + aircraft
% aircrat = load('707_Sound_for_Simulation.mat');
% Pri_1 = aircrat.PilingNoise(1:153945);

% MRT noise
[x_input_test, fs_file] = audioread('bandpassed_200_700.wav');
Pri_1 = resample(x_input_test, fs, fs_file);
Pri_1 = Pri_1(:,1);
% 使用 d50（示例点）作为测试路径
test_file = 'PriPath_Pri_d20_90.mat';
test_data = load(fullfile(path_dir, test_file));
G_test = test_data.G_matrix;
% 构造两个参考路径（如电→refL 和 电→refR）
P_refL_test = resample(G_test(:,1), fs, 48000);  % ch1→ch2
P_refR_test = resample(G_test(:,2), fs, 48000);  % ch1→ch3
P_err_test  = resample(G_test(:,3), fs, 48000);  % ch1→ch4（电→err）
% 参考通道分别通过各自路径
x_refL = filter(P_refL_test, 1, Pri_1);  % 电→refL
x_refR = filter(P_refR_test, 1, Pri_1);  % 电→refR
% 通过次级路径 S（ref→err）
Rf_L = filter(S, 1, x_refL);
Rf_R = filter(S, 1, x_refR);
Rf_test = [Rf_L, Rf_R];  % 拼接成双通道参考 [T × 2]
% 构造误差信号（电→err）
Dis_1 = filter(P_err_test, 1, Pri_1);  % 初级路径扰动

%Normalize初始化
fan_in = Len_N;         % 每通道输入长度
fan_out = Len_N * 2;    % 多参考输出长度
limit = sqrt(6) / 512;
% 初始化控制滤波器 W_norm 为 uniform(-limit, limit)
Wc_norm = (2*rand(2*Len_N,1) - 1) *limit;
% 测试 MultiRef FxLMS
Wc_zero = zeros(2*Len_N, 1);  % 双通道控制器
muw = 0.001;
[Er_zero, ~] = FxLMS_MultiRef(Len_N, Wc_zero, Dis_1, Rf_test, muw);
[Er_maml, ~] = FxLMS_MultiRef(Len_N, Wc, Dis_1, Rf_test, 5*muw);
[Er_norm, ~] = FxLMS_MultiRef(Len_N, Wc_norm, Dis_1, Rf_test, muw);
% 绘图
figure;
plot((0:length(Dis_1)-1)/fs, Dis_1, ...
     (0:length(Er_zero)-1)/fs, Er_zero, ...
     (0:length(Er_norm)-1)/fs, Er_norm, ...
     (0:length(Er_maml)-1)/fs, Er_maml);
title('Aircraft noise cancellation on d50 (test) — MultiRef');
xlabel('Time (seconds)');
ylabel('Error signal');
legend({'ANC off','FxLMS (zero-init)','FxLMS (Normalize-init)','FxLMS (MAML-init)'});
grid on;

%% 直接使用 d20 路径训练的 FxLMS 控制器，测试在 d50 上的泛化能力

% 用 d20 路径构造一个训练样本用于 FxLMS 训练
d20_data = load(fullfile(path_dir, 'PriPath_Pri_d20_180.mat'));
d20_key = fieldnames(d20_data);
G_d20 = d20_data.G_matrix;
P_refL_d20 = resample(G_d20(:,1), fs, 48000);  % ch1→ch2
P_refR_d20 = resample(G_d20(:,2), fs, 48000);  % ch1→ch3
P_err_d20  = resample(G_d20(:,3), fs, 48000);  % ch1→ch4

% 用 aircraft 噪声作为训练信号（同一个）
% Dis_train = filter(P_d20, 1, Pri_1);
% Rf_train  = filter(S, 1, Pri_1);

% 用与 MAML 相同的白噪声训练
x_input_train = filter(broadband_filter, 1, randn(N, 1));
x_refL_train = filter(P_refL_d20, 1, x_input_train);   % 电→refL
x_refR_train = filter(P_refR_d20, 1, x_input_train);   % 电→refR
Rf_L = filter(S, 1, x_refL_train);
Rf_R = filter(S, 1, x_refR_train);
Rf_train = [Rf_L, Rf_R];   % 双参考信号

Dis_train = filter(P_err_d20, 1, x_input_train);  % 电→err

% 用 FxLMS 训练出控制滤波器 W_d20
Wc_init_d20 = zeros(2*Len_N, 1);
muw_2 = 0.002;
[Er_d20_train, W_d20] = FxLMS_MultiRef(Len_N, Wc_init_d20, Dis_train, Rf_train, muw_2);

figure;
plot(Er_d20_train);
title('FxLMS Training Curve on d20 path (MultiRef)');
xlabel('Iteration'); ylabel('Error signal'); grid on;    




%%
% 用这个滤波器去测试 d50 路径下的降噪效果
muw_3 = 0.001;
Er_d20 = FxLMS_MultiRef(Len_N, W_d20, Dis_1, Rf_test, muw_3);

% 画图
figure;
plot((0:length(Dis_1)-1)/fs, Dis_1, ...
     (0:length(Er_zero)-1)/fs, Er_zero, ...
     (0:length(Er_d20)-1)/fs, Er_d20,...
     (0:length(Er_maml)-1)/fs, Er_maml);
title('ANC Comparison on test position)');
xlabel('Time (seconds)');
ylabel('Error signal');
legend({'ANC off', ...
        'FxLMS (zero-init)', ...
        'FxLMS (normalize-init)', ...
        'FxLMS trained on the nearest position',...
        'FxLMS (MAML-init)'});
grid on;

% ---------- 1. 滑动 MSE 设置 ----------
load('tmp_extend_2ref_6P_T3.mat')
win_len = 4096;     % 滑动窗口长度
L0 = 94;            % 参考 SPL 基准（单位 dB）

extend_len = 3* win_len;
% 从 Dis_1 中提取前段，用作统一前延拓
pre_pad = Dis_1(1:extend_len);

% 对每条信号做前延拓 + 滑动均方平滑 + 截取
x1 = [Dis_1(2*extend_len+1:3*extend_len); Dis_1];
x2 = [Dis_1(2*extend_len+1:3*extend_len); Er_zero];
x3 = [Extend_d20(2*extend_len+1:3*extend_len); Er_d20];
x4 = [Extend_maml(2*extend_len+1:3*extend_len); Er_maml];

mse1 = 10*log10(movmean(x1.^2, win_len, 'Endpoints','shrink') + 1e-10);
mse2 = 10*log10(movmean(x2.^2, win_len, 'Endpoints','shrink') + 1e-10);
mse3 = 10*log10(movmean(x3.^2, win_len, 'Endpoints','shrink') + 1e-10);
mse4 = 10*log10(movmean(x4.^2, win_len, 'Endpoints','shrink') + 1e-10);


% 截取回原始长度
mse_off   = mse1(extend_len/2+1 : extend_len/2+length(Dis_1)) + L0;
mse_zero  = mse2(extend_len/2+1 : extend_len/2+length(Dis_1)) + L0;
mse_d20   = mse3(extend_len/2+1 : extend_len/2+length(Dis_1)) + L0;
mse_maml  = mse4(extend_len/2+1 : extend_len/2+length(Dis_1)) + L0;

% 时间轴
t = (0:length(Dis_1)-1)/fs;

% ---------- 2. 绘图 ----------
figure;
% yyaxis left
% plot(t, Dis_1,       'Color', [0.6 0.6 0.6], 'DisplayName', 'ANC off'); hold on;
% plot(t, Er_zero,     'b',                   'DisplayName', 'FxLMS (zero-init)');
% plot(t, Er_d20, 'Color', [1 0.5 0], 'DisplayName', 'FxLMS trained on d20');
% plot(t, Er_maml,     'm',                   'DisplayName', 'FxLMS (MAML-init)');
% ylabel('Error signal amplitude');
% ylim([-1.5, 1.5]);
% 
% yyaxis right
plot(t, mse_off, 'Color',[0 0 0],  'LineWidth', 2, 'DisplayName', 'ANC off');hold on;
plot(t, mse_zero,'--','Color',[0.2 0.6 0.2], 'LineWidth', 2, 'DisplayName', 'Zero init');
plot(t, mse_d20, 'Color', [1 0.6 0], 'LineWidth', 2, 'DisplayName', 'Single-task init');
plot(t, mse_maml,'Color',[0.25 0.25 1],'LineWidth', 2, 'DisplayName', 'MAML init');
ylabel('MSE (dB)');

xlabel('Time (seconds)');
title('ANC Comparison on test position (with MSE)');
ylim([45 95]);
grid on;
legend('Location', 'northeast');
set(gca, 'FontName', 'Times New Roman', 'FontSize', 14);

% ---------- 计算平均 MSE（单位 dB） ----------
mean_mse_dB = @(x) 10*log10(mean(x.^2) + 1e-10) + L0;

avg_off   = mean_mse_dB(Dis_1);
avg_zero  = mean_mse_dB(Er_zero);
avg_fxl   = mean_mse_dB(Er_d20);
avg_maml  = mean_mse_dB(Er_maml);

% ---------- 打印输出 ----------
fprintf('\n===== Average MSE (dB SPL) on test position T1 =====\n');
fprintf('ANC off:           %.2f dB\n', avg_off);
fprintf('Zero init:         %.2f dB\n', avg_zero);
fprintf('Single-task init:  %.2f dB\n', avg_fxl);
fprintf('MAML init:         %.2f dB\n', avg_maml);
fprintf('=====================================================\n\n');



%% 频谱分析 —— MAML vs d20 vs 未控制

% 分析参数
nfft = 2048;
window = hann(nfft);
overlap = floor(0.5 * nfft);
sensitivity = 36;
L0 = 20*log10(5e4*11.9/sensitivity) + 40;

% 提取误差稳态部分
E_tail_off  = Er_zero(end*1/2:end);     % ANC off
E_tail_zero = Er_zero(end*1/2:end);     % zero init
E_tail_fxl  = Er_d20(end*1/2:end);      % single-task init
E_tail_maml = Er_maml(end*1/2:end);     % maml init

% Welch 频谱估计
[Pe_off,  f] = pwelch(E_tail_off,  window, overlap, nfft, fs);
[Pe_zero, ~] = pwelch(E_tail_zero, window, overlap, nfft, fs);
[Pe_fxl,  ~] = pwelch(E_tail_fxl,  window, overlap, nfft, fs);
[Pe_maml, ~] = pwelch(E_tail_maml, window, overlap, nfft, fs);

% 转为 SPL
SPLe_off   = L0 + 10*log10(Pe_off);
SPLe_zero  = L0 + 10*log10(Pe_zero);
SPLe_fxl   = L0 + 10*log10(Pe_fxl);
SPLe_maml  = L0 + 10*log10(Pe_maml);

% 绘图
f_max = 1000;
figure;
plot(f, SPLe_off,  'Color', [0 0 0],       'LineWidth', 1.8); hold on;  % 黑
plot(f, SPLe_zero, 'Color', [0.2 0.6 0.2], 'LineWidth', 1.8, 'LineStyle','--');  % 绿虚线
plot(f, SPLe_fxl,  'Color', [1 0.6 0],     'LineWidth', 1.8);           % 橙
plot(f, SPLe_maml, 'Color', [0.25 0.25 1], 'LineWidth', 1.8);           % 紫蓝

xlabel('Frequency (Hz)', 'FontWeight', 'bold');
ylabel('SPL (dB)', 'FontWeight', 'bold');
xlim([20 f_max]);
ylim([-30 100]);
% ylim([10 f_max]);
% yticks(60:90);
legend({'ANC off', ...
        'Zero init', ...
        'Single-task init', ...
        'MAML init'}, ...
        'Location', 'southwest');

set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
         'XGrid', 'on', 'YGrid', 'on', 'GridLineStyle', ':', 'GridAlpha', 1);


%%
%% === 直接用 d20 路径的维纳解，测试在 d50 上的泛化能力 ===================
addpath('E:\NTU\Code\MATLAB_Code_NJU')
% ---------- 1. 读取 d20 训练路径 ----------
d20_mat  = fullfile(path_dir,'PriPath_Pri_d50_180.mat');
G_d20    = load(d20_mat).G_matrix;

P_refL_d20 = resample(G_d20(:,1), fs, 48000);  % ch1→ch2
P_refR_d20 = resample(G_d20(:,2), fs, 48000);  % ch1→ch3
P_err_d20  = resample(G_d20(:,3), fs, 48000);  % ch1→ch4 (电→err)

% ---------- 2. 生成训练信号 ----------
% x_train = filter(broadband_filter, 1, randn(N,1));  % 与 MAML 相同的白噪声
x_train = Pri_1;  % 与 MAML 相同的白噪声
x_refL  = filter(P_refL_d20,1,x_train);             % 电→refL
x_refR  = filter(P_refR_d20,1,x_train);             % 电→refR
Rf_L    = filter(S,1,x_refL);                       % refL→err
Rf_R    = filter(S,1,x_refR);                       % refR→err
Rf_train  = [Rf_L, Rf_R];                           % [N × 2] 双参考
Dis_train = filter(P_err_d20,1,x_train);            % 电→err  (目标 d)

% ---------- 3. 用维纳解求多参考单误差控制器 ----------
filter_len = Len_N - 1;   % 控制滤波器阶数 (与 Len_N 对齐)
beta       = 0.00001;           % 相关矩阵指数加权因子 (0 = 等权)
sec_path = S(:);         % 确保列向量
sec_path = reshape(sec_path, [], 1);  % [M × 1] 符合函数要求          % 单次级源 ⇒ sec_path 为 [len × 1] 列向量

% -- 调用自定义函数 mimo_wiener_new(ref,E,filter_len,sec_path,beta) --
[W_d20, e_20, ~] = mimo_wiener_new(Rf_train, Dis_train, filter_len, sec_path, beta);

% reshape 为与 FxLMS/MAML 相同的列向量格式 [2*Len_N × 1]
W_d20 = W_d20(:);

% ---------- 4. 将维纳解带入 d50 测试场景 ----------
muw_3 = 0.000;  % 测试时不再自适应，只看初始化效果
Er_d20 = FxLMS_MultiRef(Len_N, W_d20, Dis_1, Rf_test, muw_3);

% ---------- 5. 绘图比较 ----------
figure;
plot((0:length(Dis_1)-1)/fs, Dis_1, ...
     (0:length(Er_zero)-1)/fs, Er_zero, ...
     (0:length(Er_d20)-1)/fs, Er_d20, ...
     (0:length(Er_maml)-1)/fs, Er_maml);
title('ANC Comparison on test position (d50)');
xlabel('Time (seconds)'); ylabel('Error signal');
legend({'ANC off', ...
        'FxLMS (zero-init)', ...
        'Wiener-init (d20 → d50)', ...
        'MAML-init (→ d50)'});
grid on;


disp(size(W_d20))        % 应为 [2*Len_N, 1]
disp(size(Rf_test))      % 应为 [T, 2]
disp(size(Dis_1))        % 应为 [T, 1]

% 可视化两个通道的滤波器幅度
figure;
subplot(2,1,1); plot(W_d20(1:Len_N)); title('Wiener filter for refL');
subplot(2,1,2); plot(W_d20(Len_N+1:end)); title('Wiener filter for refR');

