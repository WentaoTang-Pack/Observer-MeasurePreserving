function x_orbit = Lorenz_simulate(x, dt, T)
if nargin<2
    dt = 0.01;
end
tspan = 0:dt:T; x_orbit = zeros(length(tspan), 3);
x_orbit(1, :) = x';
for k = 1:length(tspan)-1
    x = Lorenz_forward(x, dt); x_orbit(k+1, :) = x';
end
end