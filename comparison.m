%% Load data from our experiments and reconstruct observers
load('test1.mat'); c1 = c_best; z_KRR1 = z_KRR;
width_z = width_z_best; kernel_z = @(zdata, z) exp(-vecnorm(zdata-z', 2, 2).^2/width_z^2);
predictor1 = @(z) c1'*kernel_z(z_KRR1, z);
load('test2.mat'); c2 = c; z_KRR2 = z_KRR;
predictor2 = @(z) c2'*kernel_z(z_KRR2, z);
load('test3.mat'); c3 = c; z_KRR3 = z_KRR;
predictor3 = @(z) c3'*kernel_z(z_KRR3, z);

% EKF
dt = 0.01; b = 0.9; C_lin = [0, 1, 0];  
% Raghavan
A_rag = [-10, 10, 0; 28, -1, 0; 0, 0, -8/3]; gamma = 1; 
ep = 0.0001; 
[P_rag, ~, ~] = icare(A_rag', C_lin', (1+ep)*eye(3), ep, zeros(3, 1), eye(3), gamma^2*eye(3)); 
L_rag = 1/2/ep*P_rag*C_lin'*dt; % discrete-time

%% Run observers
h = @(x) x(2); 
A = [b, 0, 0; 1-b, b, 0; 0, 1-b, b]; B = [1-b; 0; 0]; m = size(A, 1);
t_sim = 20; dt = 0.01; t_span = 0:dt:t_sim; 
x_sim = zeros(length(t_span), 3); z_sim = zeros(length(t_span), m); 
% set up the observers
x_est1 = x_sim; x_est2 = x_sim; x_est3 = x_sim; x_est_LIP = x_sim; 
x_sim(1, :) = [20, 20, 20]; z_sim(1, :) = [10, 10, 10]; 
Lorenz = @(x) [10*(x(2)-x(1)); x(1)*(28-x(3))-x(2); x(1)*x(2)-8/3*x(3)];
for k = 1:length(t_span)-1
    fprintf('Simulation at %d seconds. \n', k*dt)
    if k == 1
        x_est1(k, :) = predictor1(z_sim(k, :)')';
        x_est2(k, :) = predictor2(z_sim(k, :)')';
        x_est3(k, :) = predictor3(z_sim(k, :)')';
    end
    y = h(x_sim(k, :)');
    x_sim(k+1, :) = (Lorenz_forward(x_sim(k, :)', dt))';
    z_sim(k+1, :) = (A*z_sim(k, :)' + B*y)';
    x_est1(k+1, :) = predictor1(z_sim(k+1, :)')'; 
    x_est2(k+1, :) = predictor2(z_sim(k+1, :)')'; 
    x_est3(k+1, :) = predictor3(z_sim(k+1, :)')';
    x_est_LIP(k+1, :) = (x_est_LIP(k, :)' + dt*Lorenz(x_est_LIP(k, :)') + L_rag*(y - C_lin*x_est_LIP(k, :)'))';
end
MSE1 = 1/length(t_span(301:end))*norm(x_est1(301:end, :) - x_sim(301:end, :), 'F')^2;
MSE2 = 1/length(t_span(301:end))*norm(x_est2(301:end, :) - x_sim(301:end, :), 'F')^2;
MSE3 = 1/length(t_span(301:end))*norm(x_est3(301:end, :) - x_sim(301:end, :), 'F')^2;
MSE_LIP = 1/length(t_span(301:end))*norm(x_est_LIP(301:end, :) - x_sim(301:end, :), 'F')^2;
save("Lorenz_observer_comparison.mat", 'x_sim', 'z_sim', 'x_est1', 'x_est2', 'x_est3', 'x_est_LIP');

%% Plot the comparison
figure; legends = {'Truth', 'Model-based', 'Alg. 1', 'Alg. 2', 'Alg. 3'}; 
tiledlayout(3, 1, 'TileSpacing', 'Compact', 'Padding', 'tight'); 
for k = 1:3
    nexttile; hold on, 
    plot(t_span, x_sim(:, k), 'color', 0.75*[1,1,1], 'LineWidth', 2.0);
    plot(t_span, x_est_LIP(:, k), 'color', 'k', 'LineWidth', 0.5);
    plot(t_span, x_est1(:, k), 'LineWidth', 1.0);
    plot(t_span, x_est2(:, k), 'LineWidth', 1.0);
    plot(t_span, x_est3(:, k), 'LineWidth', 1.0); 
    if k == 1
        legend(legends, 'location', 'southeast', 'Orientation','horizontal');
    end
    if k == 3
        xlabel('$t$', 'interpreter', 'latex');
    end
    ylabel(['$\hat{x}_{', num2str(k), '}(t)$'], 'interpreter', 'latex');
end