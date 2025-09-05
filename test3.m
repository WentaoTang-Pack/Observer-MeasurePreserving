close all
addpath('C:\Users\wtang23\Dropbox\1 - Manuscripts\036Koopman-Automatica2025\Codes-SpecRKHS-Conradie\utils');
addpath('C:\Users\wtang23\Dropbox\1 - Manuscripts\036Koopman-Automatica2025\Codes-SpecRKHS-Conradie\examples');
addpath('C:\Users\wtang23\Dropbox\1 - Manuscripts\036Koopman-Automatica2025\Codes-SpecRKHS-Conradie\src');

%% 1. Sampling
clear; rng(1); 
dt = 0.01; no_steps = 20; no_traj = 250; M = no_traj*no_steps; % total amount of data
x0 = 50*(rand(3,no_traj) - 0.5); x0(3,:) = x0(3,:)+25; % initialization
x_prev = zeros(M, 3); x_data = zeros(M, 3);
for i=1:no_traj 
    x_orbit = Lorenz_simulate(x0(:, i), dt, 3+no_steps*dt); 
    x_orbit = x_orbit(end-no_steps:end, :); 
    for j=1:no_steps
        x_prev((i-1)*no_steps+j, :) = x_orbit(j, :); x_data((i-1)*no_steps+j, :) = x_orbit(j+1, :);
    end
end
figure; hold on, view(3);
scatter3(x_data(:, 1), x_data(:, 2), x_data(:, 3), 12, 'b'); 
scatter3(x_prev(:, 1), x_prev(:, 2), x_prev(:, 3), 12, 'r'); 
xlabel('$x_1$', 'Interpreter', 'latex'), ylabel('$x_2$', 'Interpreter', 'latex'), 
zlabel('$x_3$', 'Interpreter', 'latex'), grid on; 

%% 2. Pseudoeigenfunctions
width_x = 10; kernel_x = @(x1, x2) wendland(vecnorm(x1-x2), width_x);
fprintf('Preparing kernel matrices... \n')
[G, A, R] = generate_matrices_kernelized(x_data', x_prev', kernel_x); 
G = (G+G')/2; R = (R+R')/2; r = 500; % reduced rank

fprintf('Computing pseudoeigenfunctions... \n')
p = 600; 
angles = linspace(-pi/2, pi/2, p+1); 
angles = angles(1:end-1) + (angles(2) - angles(1))/2; 
img = sqrt(-1); lambda = exp(img*angles); 
res = zeros(1,length(angles)); 
pefuns = zeros(M, length(lambda)); % holding the vectors representing pseudoeigenfunctions
% parallel computing
pf = parfor_progress(p);
pfcleanup = onCleanup(@() delete(pf));
for i = 1:p
    [res(i),pefuns(:,i)] = pseudoeigenfunction(G,A,R,lambda(i),r);
    temp = real(pefuns(:,i)'*G*pefuns(:,i)); pefuns(:,i) = pefuns(:,i)/sqrt(temp); 
    parfor_progress(pf);
end
% save('Lorenz_pseudo.mat', 'res', 'pefuns', 'G', 'lambda', 'M', 'x_data', 'p');
% sifting
% load('Lorenz_pseudo.mat');
res_threshold = max(res); booleans = (res<=res_threshold);
pefuns_cut = pefuns(:, booleans); lambda_cut = lambda(booleans); p_cut = size(pefuns_cut, 2);
h = @(x) x(2); h_data = zeros(M, 1);
for i = 1:M
    h_data(i) = h(x_data(i, :));
end
h_on_pefuns = h_data'*pefuns_cut;

%% 3. KRR data preparation
pick_index = 1:5:M; x_KRR = x_data(pick_index, :); G_KRR = G(pick_index, :);
n = size(x_KRR, 1); m = 3; l = 50; 
fprintf('Computing kernel interpolation of kappa_x... \n') 
Psi = pefuns_cut'*G*pefuns_cut; % inner products of the pseudoeigenfunctions
c_x = (Psi + 1e-4*eye(p_cut)) \ (G_KRR * pefuns_cut)';
fprintf('Computing KRR data... \n')
z_KRR = zeros(n, m); b = 0.9; 
for k = 0:m-1
    temp = zeros(1, n);
    for t = 0:l-m
        coef = nchoosek(k+t, k) * b^t * (1-b)^(k+1);
        temptemp = zeros(1, n);
        for count_p = 1:p_cut 
            temptemp = temptemp + c_x(count_p, :) * (lambda_cut(count_p))^(k+t+1) * h_on_pefuns(count_p);
        end
        temp = temp + coef * temptemp;
    end
    z_KRR(:, k+1) = temp';
end
z_KRR = real(z_KRR); 

%% 4. KRR for the observer
reg_KRR = 1e-4; width_z = 10; kernel_z = @(z1, z2) exp(-norm(z1-z2)^2/width_z^2);
fprintf('Doing KRR... \n')
G_z = zeros(n, n);
for i1 = 1:n
    for i2 = 1:n
        G_z(i1, i2) = kernel_z(z_KRR(i1,:), z_KRR(i2,:));
    end
end
c = (G_z + reg_KRR*eye(n))\x_KRR;
x_pred = G_z*c; 
x_pred_error = 1/n*norm(x_pred-x_KRR, 'F')^2; 
figure; tiledlayout(1, 3, 'TileSpacing', 'Compact', 'Padding', 'tight'); 
for k = 1:3
    nexttile(k); 
    xlabel(['$x_{', num2str(k), '}$'], 'Interpreter', 'latex'), 
    ylabel(['$\widehat{\zeta_{', num2str(k), '}^\dagger}(\tilde{\zeta})$'], 'Interpreter', 'latex'), 
    hold on, scatter(x_KRR(:, k), x_pred(:, k), 12);
    hold on, plot([min(x_KRR(:, k))-2.5, max(x_KRR(:, k))+2.5], [min(x_KRR(:, k))-2.5, max(x_KRR(:, k))+2.5], 'k'); 
end
% save('test3.mat', 'x_KRR', 'z_KRR', 'reg_KRR', 'width_z', 'c', 'lambda', 'x_pred_error', 'p');