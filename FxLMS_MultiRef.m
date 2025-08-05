function [Er, W_final] = FxLMS_MultiRef(Len_Filter, Wc_initial, Dis, Rf, muw)
% FxLMS with multi-channel reference input (e.g., 2 channels)
% Inputs:
%   Len_Filter : length of one control filter (per channel)
%   Wc_initial : [2*Len_Filter × 1] initial control filter (stacked)
%   Dis        : [T × 1] disturbance
%   Rf         : [T × 2] filtered reference signals (e.g., x'_L and x'_R)
%   muw        : step size
% Outputs:
%   Er         : residual error signal
%   W_final    : final control filter

N = Len_Filter;
Wc = Wc_initial;         % 2N×1 vector
Er = zeros(length(Dis), 1);

% Buffers for each channel
XD1 = zeros(N, 1);   % for ref1 (e.g., x'_L)
XD2 = zeros(N, 1);   % for ref2 (e.g., x'_R)

for tt = 1:length(Dis)
    XD1 = [Rf(tt,1); XD1(1:end-1)];
    XD2 = [Rf(tt,2); XD2(1:end-1)];

    % Concatenate both into one vector
    X_concat = [XD1; XD2];

    y_t = Wc' * X_concat;
    e = Dis(tt) - y_t;
    Er(tt) = e;

    Wc = Wc + muw * e * X_concat;
end

W_final = Wc;
end