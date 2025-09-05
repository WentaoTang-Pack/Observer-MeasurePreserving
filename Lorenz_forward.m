function x_next = Lorenz_forward(x, dt)
if nargin<2
    dt = 0.01;
end
Lorenz = @(x) [10*(x(2)-x(1)); x(1)*(28-x(3))-x(2); x(1)*x(2)-8/3*x(3)];
Lorenz_ode = @(t, x) Lorenz(x);
[~, sol] = ode45(Lorenz_ode, linspace(0, dt, 4), x);
x_next = sol(end, :)';
end